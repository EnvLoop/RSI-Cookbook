#!/usr/bin/env bash
set -euo pipefail
: "${ENVLOOP_RECIPE_ROOT:?Recipe source root is required}"
export PYTHONPATH="$ENVLOOP_RECIPE_ROOT"
exec python3 -m envloop_recipe.engines.launcher.vlm
