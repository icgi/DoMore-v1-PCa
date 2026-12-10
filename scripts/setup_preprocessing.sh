#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"

setup_env() {
    local stage="$1" opencv="$2" max_minor="$3"
    local venv="$HOME/.venvs/domore-$stage"
    local python="$venv/bin/python"

    echo "Setting up $stage: $venv"
    if [[ ! -x "$python" ]]; then
        if ! command -v python3.8 >/dev/null; then
            echo "Install Python 3.8 with venv, then rerun setup." >&2
            exit 1
        fi
        python3.8 -m venv "$venv"
    elif ! "$python" -c 'import sys; sys.exit(not (8 <= sys.version_info.minor <= int(sys.argv[1]) and sys.version_info.major == 3))' "$max_minor"; then
        echo "Unsupported Python in $venv. Move it aside and rerun setup to create a Python 3.8 environment." >&2
        exit 1
    fi

    "$python" -m pip install --upgrade pip
    "$python" -m pip install --only-binary="$opencv" -r "requirements-$stage.txt"
}

setup_env tiling opencv-python-headless 11
setup_env normalization opencv-python 8