#!/usr/bin/env bash
set -euo pipefail

INPUT_LIST="input_list.csv"
PIPELINE_ROOT="results_S72"
OUTPUT_ROOT="results/interpretability/run1"
PATIENT=""
PLAN_ONLY=false

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
umask 077

if (( $# == 0 )); then
	set -- --input-list "$INPUT_LIST" --pipeline-root "$PIPELINE_ROOT" --output-root "$OUTPUT_ROOT"
	if [[ -n "$PATIENT" ]]; then
		set -- "$@" --patient "$PATIENT"
	fi
	if [[ "$PLAN_ONLY" == true ]]; then
		set -- "$@" --plan-only
	fi
fi

exec "${DOMORE_TILING_PYTHON:-$HOME/.venvs/domore-tiling/bin/python}" -B scripts/export_interpretability_tiles.py "$@"