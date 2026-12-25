#!/usr/bin/env bash
set -euo pipefail
: "${ENVLOOP_RECIPE_ROOT:?RECIPE_HANDOFF_MISSING}"
exec /usr/bin/python3 -I "$ENVLOOP_RECIPE_ROOT/envloop_recipe/engines/inference/serve.py"
