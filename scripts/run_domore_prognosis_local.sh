#!/usr/bin/env bash
set -euo pipefail

INPUT_LIST="examples/input_list.csv"
GPUS=(0 1)
BATCH_SIZE=10
READ_WORKERS=2
FAST_MERGE=true
KEEP_SEGMENTATION_ARTIFACTS=false
OUTPUT_ROOT="results/pipeline/batch"
PYTHON="python3"

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
umask 077

pipeline_args=(--batch-size "$BATCH_SIZE")
if [[ "$FAST_MERGE" == true ]]; then
    pipeline_args+=(--segmentation-fast-merge)
fi
if [[ "$KEEP_SEGMENTATION_ARTIFACTS" == true ]]; then
    pipeline_args+=(--keep-segmentation-artifacts)
fi

exec "$PYTHON" -B scripts/run_domore_prognosis_batch.py \
    --input-list "$INPUT_LIST" --output-root "$OUTPUT_ROOT" --read-workers "$READ_WORKERS" \
    --gpus "${GPUS[@]}" "${pipeline_args[@]}"