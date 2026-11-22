"""Provision a private native runtime from the materialized same-commit closure."""

from __future__ import annotations

import os
import platform
import shutil
import sys
import tempfile
from collections.abc import Mapping
from pathlib import Path

from ..checkpoint.publication import publication_environment
from ..protocol.handoff import load_context
from ..protocol.metrics import emit_builtin
from ..protocol.phases import TrainingPhase, emit_phase
from ..protocol.results import write_failure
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


def publish_saved(
    root: Path,
    private: Path,
    env: dict[str, str],
    ambient: Mapping[str, str],
    output: Path,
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
    state = private / "publication"
    publication_env = publication_environment(state, ambient)
    run_process(
        [
            str(python), "-I", *(["-S"] if bundled else []), "-c",
            "import os, sys\n"
            "from pathlib import Path\n"
            "sys.path.insert(0, sys.argv[1])\n"
            "if sys.argv[2]: sys.path.insert(1, sys.argv[2])\n"
            "from envloop_recipe.engines.checkpoint.publication import publish\n"
            "command = [sys.executable, '-I', *(['-S'] if sys.argv[2] else []), sys.argv[3]]\n"
            "publish(Path(sys.argv[4]), command, "
            "Path.cwd(), os.environ)\n",
            str(private / "library"), str(site) if site is not None else "", str(cli), str(output),
        ],
        cwd=state,
        env=publication_env,
        log=output / "publication.log",
        timeout=3600,
    )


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
        try:
            emit_phase(TrainingPhase.PROVISIONING)
            python = provision(root, private, env)
            metrics_env = provision_metrics(python, private, env, ambient)
            execution_env = {**env, **{key: ambient[key] for key in HANDOFF}}
            execution_env.update(metrics_env)
            # Native train/export children rebuild child_environment after that
            # materialization, restoring offline mode and private cache paths.
            execution_env.update(HF_HUB_OFFLINE="0", TRANSFORMERS_OFFLINE="0")
            emit_phase(TrainingPhase.DISPATCH)
            run_process(
                [str(python), "-m", "envloop_recipe.engines.trainer.main"],
                cwd=private,
                env=execution_env,
                log=private / "dispatch.log",
                stream_phases=True,
            )
            for step, values in read_observations(
                context.output_dir / "native-metrics.jsonl"
            ).items():
                emit_builtin(values, step=step)
            emit_phase(TrainingPhase.PUBLISHING)
            publish_saved(root, private, env, ambient, context.output_dir)
            emit_phase(TrainingPhase.SUCCEEDED)
        except BaseException:
            emit_phase(TrainingPhase.FAILED)
            write_failure(context.output_dir)
            raise
        finally:
            # Output stays empty until run's replay guard has completed. Keep evidence
            # after failures/signals too; owned venv/cache are removed by the context.
            context.output_dir.mkdir(parents=True, exist_ok=True)
            safe_tree(context.output_dir)
            with (context.output_dir / "bootstrap.log").open("xb") as output:
                for name in (
                    "ensurepip.log",
                    "installer.log",
                    "runtime-install.log",
                    "metrics-install.log",
                    "publication-install.log",
                    "dispatch.log",
                ):
                    log = private / name
                    if log.exists():
                        output.write(f"--- {name} ---\n".encode())
                        with log.open("rb") as source:
                            shutil.copyfileobj(source, output)
