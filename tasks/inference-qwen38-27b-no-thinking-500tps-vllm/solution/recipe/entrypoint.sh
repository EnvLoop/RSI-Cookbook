#!/usr/bin/env bash
set -euo pipefail
: "${ENVLOOP_RECIPE_ROOT:?RECIPE_HANDOFF_MISSING}"
exec python3 -B -I "$ENVLOOP_RECIPE_ROOT/envloop_recipe/engines/inference/serve.py"
