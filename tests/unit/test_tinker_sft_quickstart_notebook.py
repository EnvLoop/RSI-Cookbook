"""Unit tests for the Tinker-compatible SFT quickstart Jupyter notebook and notebook extra."""

from __future__ import annotations

import ast
import importlib.util
import json
import tomllib
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[2]
NOTEBOOK_PATH = REPO_ROOT / "tutorials/tinker_sft_quickstart.ipynb"
SCRIPT_PATH = REPO_ROOT / "tutorials/tinker_sft_quickstart.py"
PYPROJECT_PATH = REPO_ROOT / "pyproject.toml"


def _load_script_module() -> Any:
    spec = importlib.util.spec_from_file_location("tinker_sft_quickstart", SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_pyproject_declares_notebook_optional_dependencies() -> None:
    config = tomllib.loads(PYPROJECT_PATH.read_text(encoding="utf-8"))
    extras = config.get("project", {}).get("optional-dependencies", {})
    assert "notebook" in extras, "pyproject.toml must declare [project.optional-dependencies].notebook"
    notebook_deps = extras["notebook"]
    assert any(dep.startswith("jupyterlab") for dep in notebook_deps)
    assert any(dep.startswith("ipykernel") for dep in notebook_deps)


def test_tinker_sft_quickstart_notebook_structure_syntax_and_parity() -> None:
    raw = NOTEBOOK_PATH.read_text(encoding="utf-8")
    assert "thinking machines" not in raw.lower()

    nb = json.loads(raw)
    assert nb["nbformat"] == 4
    assert nb["nbformat_minor"] >= 5
    cells = nb["cells"]
    assert len(cells) >= 10

    code_sources: list[str] = []
    for idx, cell in enumerate(cells):
        assert cell["cell_type"] in ("markdown", "code")
        source = "".join(cell["source"])
        assert source.strip(), f"Cell {idx} is empty"
        if cell["cell_type"] == "code":
            assert cell.get("outputs") == [], f"Code cell {idx} should not commit stale outputs"
            assert cell.get("execution_count") is None
            ast.parse(source, filename=f"{NOTEBOOK_PATH.name}#cell-{idx}")
            code_sources.append(source)

    combined_code = "\n\n".join(code_sources)
    for required_symbol in (
        "Client.remote",
        "client.tinker.service_client",
        "create_lora_training_client",
        "forward_backward",
        "optim_step",
        "save_weights_for_sampler",
        "create_sampling_client",
        "service.close()",
        "cleanup_confirmed",
    ):
        assert required_symbol in combined_code, f"Notebook missing {required_symbol}"

    # Verify dataset parity with tutorials/tinker_sft_quickstart.py.
    script_mod = _load_script_module()
    data_ns: dict[str, Any] = {}
    exec(code_sources[1], data_ns)
    assert data_ns["EXAMPLES"] == [dict(ex) for ex in script_mod.EXAMPLES]
