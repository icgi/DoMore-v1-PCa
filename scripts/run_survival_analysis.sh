#!/usr/bin/env bash
set -euo pipefail

usage() {
	printf '%s\n' \
		'Usage: bash scripts/run_survival_analysis.sh --prognosis-root PATH --output-dir PATH [--outcomes-csv PATH]' \
		'  --prognosis-root PATH  Batch directory with per-patient prognosis.csv files' \
		'  --output-dir PATH      New output directory outside the batch' \
		'  --outcomes-csv PATH    Follow-up CSV; omit to export only the combined prognosis' \
		'  -h, --help            Show this help'
}

fail() {
	printf 'Survival analysis: %s\n' "$1" >&2
	exit 1
}

prognosis_root=""
output_dir=""
outcomes_csv=""
while (( $# )); do
	case "$1" in
		-h|--help) usage; exit 0 ;;
		--prognosis-root|--output-dir|--outcomes-csv)
			if (( $# < 2 )) || [[ -z "$2" || "$2" == --* ]]; then
				fail "Missing value for $1. See --help."
			fi
			;;
		*) fail "Unknown option: $1. See --help." ;;
	esac
	case "$1" in
		--prognosis-root) prognosis_root="$2" ;;
		--output-dir) output_dir="$2" ;;
		--outcomes-csv) outcomes_csv="$2" ;;
	esac
	shift 2
done

[[ -n "$prognosis_root" && -n "$output_dir" ]] || fail 'Both --prognosis-root and --output-dir are required. See --help.'
[[ -d "$prognosis_root" && -r "$prognosis_root" && -x "$prognosis_root" ]] || fail "Cannot read batch directory: $prognosis_root"
prognosis_root=$(realpath -e -- "$prognosis_root")
if [[ -n "$outcomes_csv" ]]; then
	[[ -f "$outcomes_csv" && -r "$outcomes_csv" ]] || fail "Cannot read outcomes CSV: $outcomes_csv"
	outcomes_csv=$(realpath -e -- "$outcomes_csv")
fi
[[ ! -e "$output_dir" && ! -L "$output_dir" ]] || fail "Output already exists: $output_dir"
output_dir=$(realpath -m -- "$output_dir")
case "$output_dir" in
	"$prognosis_root"|"${prognosis_root%/}/"*) fail 'Choose an output directory outside the source batch.' ;;
esac
[[ ! -e "$output_dir" && ! -L "$output_dir" ]] || fail "Output already exists: $output_dir"
output_parent=$(dirname -- "$output_dir")

command -v docker >/dev/null 2>&1 || fail 'Docker is required. Install Docker and make it available on PATH.'
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")/.." && pwd -P)
requirements="$root/requirements-statistics.txt"
dockerfile='FROM python@sha256:a83ba18aef0f865b1a4a611c2cf460fe446f2795673bbb9fe43be570439e3b39
COPY requirements-statistics.txt /tmp/requirements-statistics.txt
RUN python -m pip install --no-cache-dir -r /tmp/requirements-statistics.txt'
requirements_hash=$(sha256sum < "$requirements")
image_hash=$(printf '%s\n' "$dockerfile" "$requirements_hash" | sha256sum)
image="domore-statistics:${image_hash%% *}"
if ! docker image inspect "$image" >/dev/null 2>&1; then
	docker info --format '{{.ServerVersion}}' >/dev/null || fail 'Cannot access the Docker daemon. Check that it is running and accessible to your user.'
	build_dir=$(mktemp -d)
	trap 'rm -f -- "$build_dir/requirements-statistics.txt"; rmdir -- "$build_dir"' EXIT
	cp -- "$requirements" "$build_dir/"
	printf 'Building the Python statistics image...\n'
	docker build -t "$image" -f - "$build_dir" <<< "$dockerfile"
else
	printf 'Using the existing Python statistics image.\n'
fi

umask 077
mkdir -p -- "$output_parent"
mounts=()
bind_mount() {
	mounts+=(--mount "type=bind,\"src=${1//\"/\"\"}\",dst=$2${3:-}")
}
bind_mount "$root/scripts" /app/scripts ,readonly
bind_mount "$prognosis_root" /batch ,readonly
bind_mount "$output_parent" /output
analysis_args=(--prognosis-root /batch --output-dir "/output/${output_dir##*/}")
if [[ -n "$outcomes_csv" ]]; then
	bind_mount "$outcomes_csv" /outcomes.csv ,readonly
	analysis_args+=(--outcomes-csv /outcomes.csv)
fi

docker run --rm --network none --user "$(id -u):$(id -g)" \
	-e MPLCONFIGDIR=/tmp/matplotlib "${mounts[@]}" -w /app "$image" \
	python -B -m scripts.statistical_analysis.run_survival_analysis "${analysis_args[@]}"