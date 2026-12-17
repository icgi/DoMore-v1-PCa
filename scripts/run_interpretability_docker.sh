#!/usr/bin/env bash
set -euo pipefail

input_list="examples/input_list2.csv"
prognosis_batch="results_test/S72"
output_dir="results_test/interpretability3"
uni_weights="models/uni/pytorch_model.bin"
gpu=0
batch_size=1
n_clusters=100
lowres_tiles_per_patient=100
highres_tiles_per_patient=1000

plan_only=false
for arg in "$@"; do
	case "$arg" in
		-h|--help)
			printf '%s\n' \
				'Usage: bash scripts/run_interpretability_docker.sh [options]' \
				'Edit the paths at the top of this script before running it.' \
				'  --plan-only             Preview without a GPU, weights, or new output' \
				'  --patient ID            Run only this patient' \
				"  --n-clusters COUNT      K-means clusters per grid (default: ${N_CLUSTERS:-$n_clusters})" \
				"  --lowres-tiles-per-patient COUNT   Max LOWRES fit tiles (default: ${LOWRES_TILES_PER_PATIENT:-$lowres_tiles_per_patient})" \
				"  --highres-tiles-per-patient COUNT  Max HIGHRES fit tiles (default: ${HIGHRES_TILES_PER_PATIENT:-$highres_tiles_per_patient})" \
				'Other pipeline options are passed through to the container.'
			exit 0 ;;
		--plan-only) plan_only=true ;;
	esac
done

cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.."
umask 077

input_list="${INPUT_LIST:-$input_list}"
prognosis_batch="${PROGNOSIS_ROOT:-$prognosis_batch}"
output_dir="${OUTPUT_ROOT:-$output_dir}"
uni_weights="${UNI_CHECKPOINT:-$uni_weights}"
image="${IMAGE:-domore-interpretability:local}"

fail() {
	printf '%s\n' "$1" >&2
	exit 2
}

bind_mount() {
	case "$1" in
		*,*|*\"*|*$'\r'*|*$'\n'*) fail "Unsupported character in Docker mount path: $1" ;;
	esac
	docker_args+=(--mount "type=bind,source=$1,target=$2${3-}")
}

[[ -f "$input_list" && -r "$input_list" ]] || fail "Set input_list to a readable batch CSV: $input_list"
[[ -d "$prognosis_batch" ]] || fail "Set prognosis_batch to the completed prognosis batch: $prognosis_batch"
prognosis_root="$(realpath -e -- "$prognosis_batch")"
output_root="$(realpath -m -- "$output_dir")"
if [[ "$output_root" == "$prognosis_root" || "$output_root" == "${prognosis_root%/}/"* ]]; then
	fail 'Set output_dir to a directory outside prognosis_batch.'
fi

docker_args=(run --rm --init --pull=never --network none --user "$(id -u):$(id -g)")
bind_mount "$(realpath -e -- "$input_list")" /input/input_list.csv ,readonly
slide_roots="$(docker "${docker_args[@]}" "$image" --list-slide-roots)"

bind_mount "$prognosis_root" /input/prognosis ,readonly
while IFS= read -r slide_root; do
	[[ -d "$slide_root" ]] || fail "Slide directory from scan_location does not exist: $slide_root"
	for reserved in /input /output /model /opt/domore /bin /usr /lib /lib64 /etc /dev /proc /sys; do
		if [[ "$slide_root" == "$reserved" || "$slide_root" == "$reserved/"* || "$reserved" == "${slide_root%/}/"* ]]; then
			fail "Slide directory overlaps a container path: $slide_root. Use the README's custom mounts."
		fi
	done
	bind_mount "$slide_root" "$slide_root" ,readonly
done <<< "$slide_roots"

if [[ "$plan_only" == true ]]; then
	if [[ -d "$output_root" ]]; then
		bind_mount "$output_root" /output ,readonly
	fi
else
	[[ -f "$uni_weights" && -r "$uni_weights" ]] || fail "Set uni_weights to the readable UNI v1 checkpoint: $uni_weights"
	bind_mount "$(realpath -e -- "$uni_weights")" /model/pytorch_model.bin ,readonly
	bind_mount "$output_root" /output
	docker_args+=(--gpus "device=${GPU:-$gpu}")
	mkdir -p -- "$output_root"
fi

exec docker "${docker_args[@]}" "$image" --batch-size "${BATCH_SIZE:-$batch_size}" \
	--n-clusters "${N_CLUSTERS:-$n_clusters}" \
	--lowres-tiles-per-patient "${LOWRES_TILES_PER_PATIENT:-$lowres_tiles_per_patient}" \
	--highres-tiles-per-patient "${HIGHRES_TILES_PER_PATIENT:-$highres_tiles_per_patient}" "$@"