#!/usr/bin/env bash
set -euo pipefail
TASK_ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
TASK_PYTHON=${ALFWORLD_PYTHON:-"$TASK_ROOT/.venv/bin/python"}
export PATH="$TASK_ROOT/.toolchain/bin:$(dirname "$TASK_PYTHON"):$PATH"
"$TASK_PYTHON" -m pip install -r "$TASK_ROOT/recipe/alfworld/requirements.txt"
# Avoid a dependency on the compiler's newer libstdc++ in conda-hosted Python.
LDFLAGS="${LDFLAGS:-} -static-libstdc++ -static-libgcc" \
    "$TASK_PYTHON" -m pip install --force-reinstall --no-deps --no-cache-dir fast-downward-textworld==20.6.4
cd "$TASK_ROOT"
"$TASK_PYTHON" -m benchmarks.alfworld.prepare_data
