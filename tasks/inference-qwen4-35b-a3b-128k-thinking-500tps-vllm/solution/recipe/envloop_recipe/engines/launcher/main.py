"""Provision a private native runtime from the materialized same-commit closure."""

from __future__ import annotations

import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import BinaryIO

from ..checkpoint.live import CHECKPOINT_QUEUE, UPLOAD_TIMEOUT
from ..checkpoint.publication import publication_environment
from ..model_snapshot_cache import CACHE_HOME
from ..protocol.handoff import load_context
from ..protocol.metrics import emit_builtin
from ..protocol.phases import TrainingPhase, emit_phase
from ..protocol.results import write_failure
from ..trainer.monitor import finalize as finalize_metrics
from ..trainer.monitor import provision as provision_metrics
from ..trainer.preflight import preflight
from ..trl.outputs import read_observations
from ..utils.fs import safe_path, safe_tree
from ..utils.process import child_environment, run_process
from .host import validate_host
from .provision import provision

HANDOFF = (
    "ENVLOOP_JOB_FILE",
    "ENVLOOP_PARAMS_FILE",
    "ENVLOOP_INPUTS_FILE",
    "ENVLOOP_OUTPUT_DIR",
)

_PRE_DISPATCH_LOGS = (
    "ensurepip.log",
    "installer.log",
    "runtime-install.log",
    "metrics-install.log",
)
_POST_DISPATCH_LOGS = (
    "metrics-finalize.log",
    "publication-install.log",
)
_RESOLVING_MARKER = f"ENVLOOP_TRAINING_PHASE {TrainingPhase.RESOLVING_MODEL.value}\n".encode()


class _BootstrapLogStreamer:
    """Stream `bootstrap.log` live once `trainer.main` passes its empty-dir replay guard."""

    def __init__(self, private: Path, output_dir: Path) -> None:
        self._private = private
        self._output_dir = output_dir
        self._fp: BinaryIO | None = None
        self._dispatch_header_written = False
        self._dispatch_offset = 0

    def _replay_guard_cleared(self) -> bool:
        if self._output_dir.is_dir() and any(self._output_dir.iterdir()):
            return True
        dispatch = self._private / "dispatch.log"
        if not dispatch.is_file():
            return False
        with dispatch.open("rb") as src:
            head = src.read(8192)
        return _RESOLVING_MARKER in head

    def _open_if_needed(self) -> BinaryIO:
        if self._fp is None:
            self._output_dir.mkdir(parents=True, exist_ok=True)
            fp = (self._output_dir / "bootstrap.log").open("xb")
            self._fp = fp
            for name in _PRE_DISPATCH_LOGS:
                self._copy_whole(fp, name)
            fp.flush()
        return self._fp

    def _copy_whole(self, fp: BinaryIO, name: str) -> None:
        src_path = self._private / name
        if not src_path.is_file():
            return
        fp.write(f"--- {name} ---\n".encode())
        with src_path.open("rb") as src:
            shutil.copyfileobj(src, fp)

    def _drain_dispatch(self, fp: BinaryIO) -> None:
        dispatch = self._private / "dispatch.log"
        if not dispatch.is_file():
            return
        size = dispatch.stat().st_size
        if not self._dispatch_header_written and (size > 0 or self._fp is not None):
            fp.write(b"--- dispatch.log ---\n")
            self._dispatch_header_written = True
        if size <= self._dispatch_offset:
            return
        with dispatch.open("rb") as src:
            src.seek(self._dispatch_offset)
            data = src.read(size - self._dispatch_offset)
        if data:
            fp.write(data)
            self._dispatch_offset += len(data)
            fp.flush()

    def poll(self) -> None:
        if self._fp is None and not self._replay_guard_cleared():
            return
        fp = self._open_if_needed()
        self._drain_dispatch(fp)

    def finalize(self) -> None:
        try:
            fp = self._open_if_needed()
            for name in _POST_DISPATCH_LOGS:
                self._copy_whole(fp, name)
            self._drain_dispatch(fp)
            fp.flush()
        finally:
            if self._fp is not None:
                self._fp.close()
                self._fp = None


def _append_publication_cli_log(output: Path) -> None:
    cli_log = output / "publication-cli.log"
    pub_log = output / "publication.log"
    if not cli_log.is_file() or cli_log.is_symlink() or not pub_log.is_file() or pub_log.is_symlink():
        return
    if cli_log.stat().st_size == 0:
        return
    with pub_log.open("ab") as dst, cli_log.open("rb") as src:
        dst.write(b"--- publication-cli.log ---\n")
        shutil.copyfileobj(src, dst)


def publish_saved(
    root: Path,
    private: Path,
    env: dict[str, str],
    ambient: Mapping[str, str],
    output: Path,
    *, committed: Path | None = None, in_progress: bool = False,
) -> None:
    # The supervisor supplies one frozen public Data tool. Keep its protocol parser
    # and credentials in this isolated post-training process.
    if not ambient.get("ENVLOOP_DATA_CLI") or not ambient.get("ENVLOOP_DATA_PYTHON"):
        raise ValueError("Supervisor Data CLI and Python are required for publication")
    cli = safe_path(ambient["ENVLOOP_DATA_CLI"])
    bundled = cli.name == "el.py"
    site = safe_path(cli.parent / "site", directory=True) if bundled else None
    python = Path(ambient["ENVLOOP_DATA_PYTHON"])
    if not python.is_absolute() or not python.is_file():
        raise ValueError("Supervisor Data Python must be an absolute interpreter path")
    state = private / (f"publication-{output.name}" if in_progress else "publication")
    publication_env = publication_environment(state, ambient)
    run_process(
        [
            str(python),
            "-I",
            *(["-S"] if bundled else []),
            "-c",
            "import os, sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "if sys.argv[2]: sys.path.insert(1, sys.argv[2])\n"
            "from envloop_recipe.engines.checkpoint.publication import publish\n"
            "command = [sys.executable, '-I', *(['-S'] if sys.argv[2] else []), sys.argv[3]]\n"
            "publish(Path(sys.argv[4]), command, "
            "Path.cwd(), os.environ, committed=Path(sys.argv[5]) if sys.argv[5] else None, "
            "in_progress=sys.argv[6] == '1')\n",
            str(private / "library"),
            str(site) if site is not None else "",
            str(cli),
            str(output),
            str(committed) if committed is not None else "",
            str(int(in_progress)),
        ],
        cwd=state,
        env=publication_env,
        log=output / "publication.log",
        timeout=UPLOAD_TIMEOUT if in_progress else 3600,
    )


def publish_steps(
    root: Path, private: Path, env: dict[str, str], ambient: Mapping[str, str],
    queue: Path, output: Path,
) -> Callable[[], None]:
    next_step = 1

    def advance() -> None:
        nonlocal next_step
        staged = queue / f"checkpoint-{next_step}"
        if not (staged / "ready").is_file():
            return
        emit_phase(TrainingPhase.PUBLISHING)
        try:
            publish_saved(root, private, env, ambient, staged, in_progress=True)
        except Exception:
            for name in ("publication.log", "publication-cli.log"):
                if (staged / name).is_file():
                    shutil.copyfile(staged / name, output / name)
            raise
        shutil.rmtree(staged / "checkpoints")
        shutil.rmtree(private / f"publication-{staged.name}")
        (staged / "committed").touch(exist_ok=False)
        emit_phase(TrainingPhase.CHECKPOINT_PUBLISHED)
        next_step += 1

    return advance


def main(environ: Mapping[str, str] | None = None) -> None:
    ambient = dict(os.environ if environ is None else environ)
    context = load_context(ambient)
    preflight(context)
    validate_host(
        sys.platform, platform.machine(), sys.version_info[:2], sys.implementation.name
    )
    root = Path(ambient["ENVLOOP_RECIPE_ROOT"]).resolve(strict=True)
    if root != Path(__file__).resolve().parents[3]:
        raise ValueError("Bootstrap and runtime must come from the same Recipe closure")
    with tempfile.TemporaryDirectory(prefix="envloop-bootstrap-") as temporary:
        private = Path(temporary).resolve()
        if private.is_relative_to(context.output_dir):
            raise ValueError("Private provisioning state must be outside output_dir")
        env = child_environment(private, ambient)
        env.pop("PYTHONPATH", None)
        env.update(
            PYTHONDONTWRITEBYTECODE="1",
            GIT_CONFIG_NOSYSTEM="1",
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_TERMINAL_PROMPT="0",
        )
        python: Path | None = None
        metrics_env: dict[str, str] = {}
        bootstrap_streamer = _BootstrapLogStreamer(private, context.output_dir)
        step_pub_logs: list[bytes] = []
        try:
            emit_phase(TrainingPhase.PROVISIONING)
            if context.config.trainer == 'swift':
                python = provision(root, private, env, trainer='swift')
            else:
                python = provision(root, private, env)
            metrics_env = provision_metrics(
                python, private, env, ambient,
                isolated=context.config.trainer == 'swift',
            )
            execution_env = {**env, **{key: ambient[key] for key in HANDOFF}}
            execution_env.update(metrics_env)
            if context.config.reuse_model_snapshot:
                execution_env[CACHE_HOME] = ambient.get("XDG_CACHE_HOME", "")
            # Native train/export children rebuild child_environment after that
            # materialization, restoring offline mode and private cache paths.
            execution_env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
            queue = None
            step_poll: Callable[[], None] | None = None
            if context.config.trainer == "swift" and context.config.save_steps == 1:
                queue = private / "checkpoint-queue"
                queue.mkdir(mode=0o700)
                execution_env[CHECKPOINT_QUEUE] = str(queue)
                raw_step_poll = publish_steps(root, private, env, ambient, queue, context.output_dir)

                def _poll_steps_and_capture() -> None:
                    before = len(step_pub_logs)
                    raw_step_poll()
                    next_idx = before + 1
                    staged = queue / f"checkpoint-{next_idx}"
                    if (staged / "committed").is_file():
                        chunks: list[bytes] = []
                        for fname in ("publication.log", "publication-cli.log"):
                            fpath = staged / fname
                            if fpath.is_file() and fpath.stat().st_size > 0:
                                chunks.append(
                                    f"--- {staged.name}/{fname} ---\n".encode() + fpath.read_bytes()
                                )
                        step_pub_logs.append(b"".join(chunks))

                step_poll = _poll_steps_and_capture

            def _combined_poll() -> None:
                bootstrap_streamer.poll()
                if step_poll is not None:
                    step_poll()

            emit_phase(TrainingPhase.DISPATCH)
            run_process(
                [str(python), "-m", "envloop_recipe.engines.trainer.main"],
                cwd=private,
                env=execution_env,
                log=private / "dispatch.log",
                stream_phases=True,
                on_poll=_combined_poll,
            )
            bootstrap_streamer.poll()
            for step, values in read_observations(
                context.output_dir / "native-metrics.jsonl"
            ).items():
                emit_builtin(values, step=step)
            emit_phase(TrainingPhase.PUBLISHING)
            if queue is None:
                publish_saved(root, private, env, ambient, context.output_dir)
            else:
                if not (queue / f"checkpoint-{context.config.max_steps}" / "committed").is_file():
                    raise ValueError("Missing committed Swift optimizer checkpoint")
                publish_saved(root, private, env, ambient, context.output_dir, committed=queue)
            if step_pub_logs and (context.output_dir / "publication.log").is_file():
                with (context.output_dir / "publication.log").open("ab") as dst:
                    for block in step_pub_logs:
                        if block:
                            dst.write(block)
            _append_publication_cli_log(context.output_dir)
            emit_phase(TrainingPhase.SUCCEEDED)
        except BaseException:
            _append_publication_cli_log(context.output_dir)
            emit_phase(TrainingPhase.FAILED)
            write_failure(context.output_dir)
            raise
        finally:
            # Output stays empty until run's replay guard has completed. Keep evidence
            # after failures/signals too; owned venv/cache are removed by the context.
            context.output_dir.mkdir(parents=True, exist_ok=True)
            if python is not None and metrics_env:
                finalize_metrics(python, private, env, metrics_env, context.output_dir)
            bootstrap_streamer.finalize()
            safe_tree(context.output_dir)
