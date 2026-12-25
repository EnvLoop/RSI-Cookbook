"""Recipe entry: ``python3 -m envloop_recipe.engines.launcher``."""

import json
import os
import sys
from pathlib import Path

from .provision import SWIFT_RUNTIME


def _exec_prepared_swift() -> None:
    params_path = os.environ.get("ENVLOOP_PARAMS_FILE")
    if not params_path or not SWIFT_RUNTIME.exists():
        return
    try:
        params = json.loads(Path(params_path).read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return  # The launcher reports handoff failures in its normal result.
    if not isinstance(params, dict) or params.get("trainer") != "swift":
        return
    python = SWIFT_RUNTIME.parent / "swift/bin/python"
    if python.is_file() and Path(sys.executable) != python:
        os.execv(str(python), [str(python), "-m", "envloop_recipe.engines.launcher"])


if __name__ == "__main__":
    _exec_prepared_swift()
    from .main import main

    main()
