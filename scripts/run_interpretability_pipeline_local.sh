#!/usr/bin/env bash
set -euo pipefail

INPUT_LIST="input_list2.csv"
PIPELINE_ROOT="results_test/S72"
OUTPUT_ROOT="results_test/UNI-S72_4"
PATIENT=""
PLAN_ONLY=false
GPU="0"
BATCH_SIZE=16
N_CLUSTERS=12
PRECISION="half"
CHECKPOINT="${DOMORE_UNI_CHECKPOINT:-}"
CHECKPOINT_SHA256="${DOMORE_UNI_CHECKPOINT_SHA256:-}"
IMAGE="${DOMORE_UNI_IMAGE:-}"

usage() {
	printf '%s\n' \
		'Usage: bash scripts/run_interpretability_pipeline_local.sh [options]' \
		'  --input-list PATH          CSV used for the prognosis batch' \
		'  --pipeline-root PATH       Batch directory containing the saved tiling plans' \
		'  --output-root PATH         Fresh run directory (overrides OUTPUT_ROOT)' \
		'  --patient ID               Run all stages for only this patient' \
		'  --plan-only                Preview the tile export without writing or running later stages' \
		'  --gpu INDEX                Host GPU index for UNI' \
		'  --batch-size SIZE          Tiles per UNI batch' \
		'  --n-clusters COUNT         K-means clusters per resolution (default: 100)' \
		'  --precision half|full      UNI model and feature precision' \
		'  --checkpoint PATH          Override the repo-local UNI checkpoint' \
		'  --checkpoint-sha256 HASH   Expected digest for the UNI checkpoint' \
		'  --image IMAGE              Override the pinned cached UNI runtime'
}

while (( $# )); do
	case "$1" in
		-h|--help) usage; exit 0 ;;
		--plan-only) PLAN_ONLY=true; shift; continue ;;
		--input-list|--pipeline-root|--output-root|--patient|--gpu|--batch-size|--n-clusters|--precision|--checkpoint|--checkpoint-sha256|--image)
			if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
				printf 'Missing value for %s. See --help.\n' "$1" >&2
				exit 2
			fi
			;;
		*) printf 'Unknown option: %s. See --help.\n' "$1" >&2; exit 2 ;;
	esac
	case "$1" in
		--input-list) INPUT_LIST="$2" ;;
		--pipeline-root) PIPELINE_ROOT="$2" ;;
		--output-root) OUTPUT_ROOT="$2" ;;
		--patient) PATIENT="$2" ;;
		--gpu) GPU="$2" ;;
		--batch-size) BATCH_SIZE="$2" ;;
		--n-clusters) N_CLUSTERS="$2" ;;
		--precision) PRECISION="$2" ;;
		--checkpoint) CHECKPOINT="$2" ;;
		--checkpoint-sha256) CHECKPOINT_SHA256="$2" ;;
		--image) IMAGE="$2" ;;
	esac
	shift 2
done

if [[ ! "$N_CLUSTERS" =~ ^[1-9][0-9]*$ ]]; then
	printf '%s\n' '--n-clusters must be a positive integer.' >&2
	exit 2
fi

ROOT="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd)"
cd -- "$ROOT"
umask 077

OUTPUT_ROOT="${OUTPUT_ROOT:-results/interpretability/run_$(date -u +%Y%m%dT%H%M%SZ)_$$}"
if [[ -e "$OUTPUT_ROOT" || -L "$OUTPUT_ROOT" ]]; then
	printf 'Run directory already exists: %s. Choose a fresh --output-root.\n' "$OUTPUT_ROOT" >&2
	exit 2
fi

TILES_ROOT="${OUTPUT_ROOT%/}/tiles"
FEATURES_ROOT="${OUTPUT_ROOT%/}/features"
CLUSTERS_ROOT="${OUTPUT_ROOT%/}/clusters"
HISTOTYPING_ROOT="${OUTPUT_ROOT%/}/histotyping"
tile_command=("${DOMORE_TILING_PYTHON:-$HOME/.venvs/domore-tiling/bin/python}" -B scripts/export_interpretability_tiles.py
	--input-list "$INPUT_LIST" --pipeline-root "$PIPELINE_ROOT" --output-root "$TILES_ROOT")
uni_args=(--tiles-root "$TILES_ROOT" --output-root "$FEATURES_ROOT"
	--gpu "$GPU" --batch-size "$BATCH_SIZE" --precision "$PRECISION")
cluster_python="${DOMORE_CLUSTERING_PYTHON:-$HOME/.venvs/domore-clustering/bin/python}"
cluster_args=(--features-root "$FEATURES_ROOT" --output-root "$CLUSTERS_ROOT" --n-clusters "$N_CLUSTERS")
if [[ -n "$PATIENT" ]]; then
	tile_command+=(--patient "$PATIENT")
	uni_args+=(--patient "$PATIENT")
	cluster_args+=(--patient "$PATIENT")
fi

printf '20x tiles: %s\nUNI features: %s\nTile clusters: %s\nTile histotyping: %s\n' \
	"$TILES_ROOT" "$FEATURES_ROOT" "$CLUSTERS_ROOT" "$HISTOTYPING_ROOT"
if [[ "$PLAN_ONLY" == true ]]; then
	exec "${tile_command[@]}" --plan-only
fi

if [[ -n "$CHECKPOINT" ]]; then
	uni_args+=(--checkpoint "$CHECKPOINT")
fi
if [[ -n "$CHECKPOINT_SHA256" ]]; then
	uni_args+=(--checkpoint-sha256 "$CHECKPOINT_SHA256")
fi
if [[ -n "$IMAGE" ]]; then
	uni_args+=(--image "$IMAGE")
fi

printf '%s\n' 'Exporting 20x tiles...'
"${tile_command[@]}"

group_count="$(python3 -B -c '
import json
import sys
from scripts.assign_tile_clusters import count_fit_tiles

try:
	groups = json.load(sys.stdin)
	if not isinstance(groups, list):
		raise ValueError("Expected a list of tile groups")
	count_fit_tiles(groups, int(sys.argv[1]))
except ValueError as error:
	raise SystemExit(f"Cannot cluster this tile export: {error}")
print(len(groups))
' "$N_CLUSTERS" < "$TILES_ROOT/export_index.json")"
if [[ "$group_count" == 0 ]]; then
	printf '%s\n' 'No tiles exported; skipping UNI features, clustering, and histotyping.'
	exit 0
fi

if ! "$cluster_python" -B -c 'import h5py; from sklearn.cluster import KMeans'; then
	printf '%s\n' 'Install requirements-clustering.txt in a Python 3.11 environment and set DOMORE_CLUSTERING_PYTHON.' >&2
	exit 1
fi

printf '%s\n' 'Extracting UNI features...'
python3 -B scripts/extract_uni_features.py "${uni_args[@]}"

printf '%s\n' 'Fitting tile clusters on CPU...'
"$cluster_python" -B scripts/assign_tile_clusters.py "${cluster_args[@]}"

printf '%s\n' 'Joining tile histotyping scores...'
exec python3 -B scripts/join_tile_histotyping.py \
	--clusters-csv "$CLUSTERS_ROOT/tile_clusters.csv" --pipeline-root "$PIPELINE_ROOT" \
	--output-root "$HISTOTYPING_ROOT"