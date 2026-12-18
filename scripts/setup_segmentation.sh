#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

if [[ ${1:-} == --docker-only ]]; then
    shift
    exec bash "$ROOT/scripts/run_segmentation_docker.sh" --setup "$@"
fi

VENV_DIR="${DOMORE_VENV_DIR:-$HOME/.venvs/domore-v1-pca}"
SETUP_PYTHON="${DOMORE_SEGMENTATION_PYTHON:-python3}"

supports_segmentation() {
    "$1" -c 'import sys; sys.exit(sys.version_info < (3, 8))'
}

echo "Python environment: $VENV_DIR"

if [ -x "$VENV_DIR/bin/python" ]; then
    if ! supports_segmentation "$VENV_DIR/bin/python"; then
        echo "Existing environment at $VENV_DIR requires Python 3.8 or newer. Move it aside or set DOMORE_VENV_DIR to a new path, then rerun setup." >&2
        exit 1
    fi
else
    if ! supports_segmentation "$SETUP_PYTHON"; then
        echo "Python 3.8 or newer is required. Set DOMORE_SEGMENTATION_PYTHON to a supported interpreter (for example, python3.8)." >&2
        exit 1
    fi
    "$SETUP_PYTHON" -m venv "$VENV_DIR"
fi

"$VENV_DIR/bin/python" -m pip install 'PyYAML==6.0.2'

"$VENV_DIR/bin/python" scripts/run_segmentation.py --setup