#!/usr/bin/env bash
set -euo pipefail

INPUT_LIST="input_list2.csv"
GPUS=(0 1 2 3 4 5 6 7)
BATCH_SIZE=10
READ_WORKERS=2
FAST_MERGE=true
OUTPUT_ROOT="results_test/S72/"
PYTHON="python3"

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
umask 077

pipeline_args=(--batch-size "$BATCH_SIZE")
if [[ "$FAST_MERGE" == true ]]; then
    pipeline_args+=(--segmentation-fast-merge)
fi

exec "$PYTHON" -B scripts/run_pipeline_batch.py \
    --input-list "$INPUT_LIST" --output-root "$OUTPUT_ROOT" --read-workers "$READ_WORKERS" \
    --gpus "${GPUS[@]}" "${pipeline_args[@]}"