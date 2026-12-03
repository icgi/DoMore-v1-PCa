#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

VENV_DIR="${DOMORE_VENV_DIR:-$HOME/.venvs/domore-v1-pca}"

echo "Python environment: $VENV_DIR"

if [ ! -x "$VENV_DIR/bin/python" ]; then
    python3 -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install 'PyYAML==6.0.2'

"$VENV_DIR/bin/python" scripts/run_segmentation.py --setup