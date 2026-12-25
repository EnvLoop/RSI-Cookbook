"""Owned process groups and private, credential-free native execution."""

from __future__ import annotations

import fcntl
import json
import math
import os
import signal
import subprocess
import tempfile
import threading
import time
from collections.abc import Callable, Generator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from types import FrameType
from typing import Any, BinaryIO

_SCOPE = "_ENVLOOP_TRAINING_PROCESS_SCOPE"


class _PhaseRelay:
    """Tail bounded lines, forwarding only exact fixed diagnostics, never raw logs."""

    def __init__(self, source: BinaryIO) -> None:
        # Other Recipe closures include utils without the training protocol.
        from ..protocol.phases import PHASE_LINES

        self.allowed = PHASE_LINES
        self.source = source
        self.discarding = False

    def forward(self) -> bool:
        # Bound each poll so a verbose child cannot starve cancellation/timeout.
        for _ in range(16):
            position = self.source.tell()
            line = self.source.readline(4096)
            if not line:
                return False
            complete = line.endswith(b"\n")
            if not complete and len(line) < 4096:
                self.source.seek(position)
                return False
            if not self.discarding and line in self.allowed:
                print(line.decode().rstrip("\n"), flush=True)
            self.discarding = not complete
        return True


class ProcessFailure(RuntimeError):
    """A native child failed; its log is retained and optimizer work is not retried."""

    def __init__(self, message: str, *, exit_code: int | None = None) -> None:
        super().__init__(message)
        self.exit_code = exit_code


def child_environment(
    private: Path, source: Mapping[str, str] | None = None
) -> dict[str, str]:
    ambient = os.environ if source is None else source
    # Allow execution/device settings; never inherit service credentials or Ray discovery.
    allowed = {
        "PATH",
        "LANG",
        "LC_ALL",
        "CUDA_VISIBLE_DEVICES",
        "LD_LIBRARY_PATH",
        "DYLD_LIBRARY_PATH",
        "PYTHONPATH",
        "HF_XET_HIGH_PERFORMANCE",
    }
    env = {key: value for key, value in ambient.items() if key in allowed}
    private.mkdir(parents=True, exist_ok=True, mode=0o700)
    for name, relative in {
        "HOME": "home",
        "TMPDIR": "tmp",
        "HF_HOME": "hf",
        "XDG_CACHE_HOME": "cache",
        "RAY_TMPDIR": "ray",
    }.items():
        path = private / relative
        path.mkdir(mode=0o700, exist_ok=True)
        env[name] = str(path)
    env.update(
        # Provider containers may run an unregistered UID. PyTorch's cache
        # initialization calls getpass.getuser(); keep it independent of passwd
        # while never inheriting the caller's username or login identity.
        USER=f"uid-{os.getuid()}",
        LOGNAME=f"uid-{os.getuid()}",
        HF_HUB_DISABLE_IMPLICIT_TOKEN="1",
        HF_HUB_OFFLINE="1",
        TRANSFORMERS_OFFLINE="1",
        USE_HUB_KERNELS="0",
        WANDB_MODE="disabled",
        PYTHONUNBUFFERED="1",
    )
    return env


@contextmanager
def _registry(scope: Path) -> Generator[dict[str, Any], None, None]:
    with (scope / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        try:
            state = scope / "state.json"
            data = (
                json.loads(state.read_text())
                if state.exists()
                else {"closed": False, "groups": {}}
            )
            yield data
            state.write_text(json.dumps(data))
        finally:
            fcntl.flock(lock, fcntl.LOCK_UN)


def _process_info(pid: int) -> tuple[str, bool] | None:
    """Linux kernel birth identity; ps is only a macOS development fallback."""
    try:
        if Path("/proc").is_dir():
            # comm can contain spaces and closing parentheses; fields start after it.
            fields = Path(f"/proc/{pid}/stat").read_text().rsplit(")", 1)[1].split()
            return fields[19], fields[0] == "Z"
        result = subprocess.run(
            ["ps", "-p", str(pid), "-o", "stat=", "-o", "lstart="],
            capture_output=True,
            text=True,
            timeout=2,
        )
        fields = result.stdout.strip().split(maxsplit=1)
        return (fields[1], "Z" in fields[0]) if len(fields) == 2 else None
    except (FileNotFoundError, ProcessLookupError):
        return None


def _identity(pid: int) -> str | None:
    info = _process_info(pid)
    return info[0] if info else None


def _kill_group(pid: int, sig: int) -> None:
    try:
        os.killpg(pid, sig)
    except ProcessLookupError:
        pass
    except PermissionError:
        # macOS reports EPERM for a group with only an unreaped zombie.
        info = _process_info(pid)
        if info is None or not info[1]:
            raise


def _reap_child(scope: Path, child: subprocess.Popen[bytes]) -> int | None:
    with _registry(scope) as registry:
        if child.returncode is not None:
            return child.returncode
        info = _process_info(child.pid)
        if info is not None and not info[1]:
            return None
        if info is not None:
            # The leader is still unreaped, so its PGID cannot yet be reused.
            _kill_group(child.pid, signal.SIGKILL)
        code = child.poll()
        if code is not None:
            registry["groups"].pop(str(child.pid), None)
        return code


def _signal_owned(scope: Path, pid: str, identity: str, sig: int) -> bool:
    with _registry(scope) as registry:
        if registry["groups"].get(pid) != identity or _identity(int(pid)) != identity:
            return False
        _kill_group(int(pid), sig)
        return True


def _stop_owned(
    scope: Path,
    pid: str,
    identity: str,
    child: subprocess.Popen[bytes] | None = None,
    *,
    signal_first: bool = True,
) -> None:
    if signal_first and not _signal_owned(scope, pid, identity, signal.SIGTERM):
        return
    deadline = time.monotonic() + 3
    while time.monotonic() < deadline:
        if child is not None and _reap_child(scope, child) is not None:
            return
        with _registry(scope) as registry:
            if (
                registry["groups"].get(pid) != identity
                or _identity(int(pid)) != identity
            ):
                return
        time.sleep(0.02)
    _signal_owned(scope, pid, identity, signal.SIGKILL)
    if child is None:
        # A supervisor below us owns reaping. Confirm its child stopped before
        # progressing upward to that supervisor, without holding the registry lock.
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            info = _process_info(int(pid))
            if info is None or info[0] != identity or info[1]:
                return
            time.sleep(0.02)
        raise ProcessFailure("Owned descendant did not stop after SIGKILL")


def run_process(
    command: Sequence[str],
    *,
    cwd: Path,
    env: Mapping[str, str],
    log: Path,
    timeout: float = 86400,
    stream_phases: bool = False,
    on_poll: Callable[[], None] | None = None,
) -> None:
    if not command or not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("A command and bounded positive timeout are required")
    inherited = os.environ.get(_SCOPE)
    # Only this call creates/removes its registry; nested calls register in that scope.
    with tempfile.TemporaryDirectory(prefix="envloop-process-") as temporary:
        scope = Path(inherited or temporary)
        _run_owned(command, cwd, env, log, timeout, scope, inherited is None, stream_phases, on_poll)


def _run_owned(
    command: Sequence[str],
    cwd: Path,
    env: Mapping[str, str],
    log: Path,
    timeout: float,
    scope: Path,
    root: bool,
    stream_phases: bool,
    on_poll: Callable[[], None] | None,
) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    child: subprocess.Popen[bytes] | None = None
    pending_signal: list[int] = []
    owns_handler = threading.current_thread() is threading.main_thread()

    def terminate(signum: int, frame: FrameType | None) -> None:
        # Registration and cleanup cannot be interrupted halfway by repeated signals.
        pending_signal.append(signum)

    previous = signal.signal(signal.SIGTERM, terminate) if owns_handler else None
    try:
        with log.open("xb") as output, log.open("rb") as source:
            relay = _PhaseRelay(source) if stream_phases else None
            with _registry(scope) as registry:
                if registry["closed"]:
                    raise ProcessFailure("Native process scope is closing")
                child = subprocess.Popen(
                    list(command),
                    cwd=cwd,
                    env={**env, _SCOPE: str(scope)},
                    stdin=subprocess.DEVNULL,
                    stdout=output,
                    stderr=subprocess.STDOUT,
                    start_new_session=True,
                )
                identity = _identity(child.pid)
                if identity is not None:
                    registry["groups"][str(child.pid)] = identity
            if identity is None:
                child.kill()
                child.wait(timeout=3)
                raise ProcessFailure("Cannot establish owned process identity")
            deadline = time.monotonic() + timeout
            try:
                while True:
                    if relay is not None:
                        relay.forward()
                    if pending_signal:
                        raise ProcessFailure(
                            f"Native execution interrupted by signal {pending_signal[-1]}; evidence: {log}"
                        )
                    if time.monotonic() >= deadline:
                        raise ProcessFailure(
                            f"Native process timed out; evidence: {log}"
                        )
                    code = _reap_child(scope, child)
                    if code is not None:
                        break
                    if on_poll is not None:
                        on_poll()
                    time.sleep(0.02)
            finally:
                if root:
                    with _registry(scope) as registry:
                        registry["closed"] = True
                        groups = list(registry["groups"].items())
                    # Request dispatch cleanup once. Repeated SIGTERM after its
                    # handler is restored could interrupt its temporary-state cleanup.
                    _signal_owned(scope, str(child.pid), identity, signal.SIGTERM)
                    # Descendants register after their supervisor. Stop them first so
                    # dispatch can reap native children and complete its private cleanup.
                    for pid, birth in reversed(groups):
                        _stop_owned(
                            scope,
                            pid,
                            birth,
                            child if int(pid) == child.pid else None,
                            signal_first=int(pid) != child.pid,
                        )
                else:
                    with _registry(scope) as registry:
                        closing = registry["closed"]
                    if not closing:
                        _stop_owned(scope, str(child.pid), identity, child)
                # Root escalation has already stopped descendants. Nested calls only
                # await reaping during root shutdown, never race to kill dispatch.
                deadline = time.monotonic() + 6
                while _reap_child(scope, child) is None:
                    if time.monotonic() >= deadline:
                        raise ProcessFailure("Owned child did not exit during cleanup")
                    time.sleep(0.02)
                if relay is not None:
                    # The owned child has stopped; drain its finite tail once.
                    while relay.forward():
                        pass
            if code != 0:
                raise ProcessFailure(f"Native process exited {code}; evidence: {log}", exit_code=code)
    finally:
        if owns_handler:
            signal.signal(signal.SIGTERM, previous)
