#!/usr/bin/env bash
set -euo pipefail

n_superclusters=""

usage() {
	printf '%s\n' \
		'Usage: bash scripts/run_interpretability_figures.sh RUN_DIR [--n-superclusters COUNT]' \
		'Generate both figure sets for a completed LOWRES and HIGHRES run.' \
		'--n-superclusters COUNT sets the count for both grids, overriding n_superclusters in this script.' \
		'Without the flag, a blank n_superclusters setting uses the automatic count.' \
		'Uses IMAGE (default: domore-interpretability:local) without a GPU or UNI weights.'
}

fail() {
	printf '%s\n' "$1" >&2
	exit 2
}

run_dirs=()
while (( $# )); do
	case "$1" in
		-h|--help) usage; exit 0 ;;
		--n-superclusters|--n-superclusters=*)
			if [[ "$1" == --n-superclusters ]]; then
				shift
				n_superclusters="${1-}"
			else
				n_superclusters="${1#*=}"
			fi
			[[ "$n_superclusters" =~ ^[0-9]*[1-9][0-9]*$ ]] || fail '--n-superclusters requires a positive integer.'
			;;
		--) shift; run_dirs+=("$@"); break ;;
		-*) fail "Unknown option: $1" ;;
		*) run_dirs+=("$1") ;;
	esac
	shift
done
if (( ${#run_dirs[@]} != 1 )); then
	usage >&2
	exit 2
fi

umask 077
IFS= read -r -d '' run_root < <(realpath -ez -- "${run_dirs[0]}") || fail "Run directory does not exist: ${run_dirs[0]}"
case "$run_root" in
	*,*|*\"*|*$'\r'*|*$'\n'*) fail "Unsupported character in Docker mount path: $run_root" ;;
esac
for input in clusters histotyping tiles; do
	[[ -d "$run_root/$input" ]] || fail "Missing input directory: $run_root/$input"
done

outputs=(superclusters cluster_tile_figures)
for output in "${outputs[@]}"; do
	if [[ -e "$run_root/$output" || -L "$run_root/$output" ]]; then
		fail "Figure output already exists: $run_root/$output"
	fi
done

supercluster_args=()
if [[ -n "$n_superclusters" ]]; then
	supercluster_args+=("--n-superclusters=$n_superclusters")
fi

staging="$(mktemp -d -- "$run_root/.figures.XXXXXXXX")"
trap 'rm -rf -- "$staging"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

docker run --rm --init --pull=never --network none --user "$(id -u):$(id -g)" \
	--env NVIDIA_VISIBLE_DEVICES=void --env MPLBACKEND=Agg --env MPLCONFIGDIR=/tmp/matplotlib \
	--mount "type=bind,source=$run_root,target=/input/run,readonly" \
	--mount "type=bind,source=$staging,target=/output" \
	--entrypoint /bin/bash "${IMAGE:-domore-interpretability:local}" -euc '
		python -B /opt/domore/scripts/supercluster_analysis.py \
			--run-root /input/run --output-root /output/superclusters "$@"
		python -B /opt/domore/scripts/plot_cluster_tile_summary.py \
			--histotyping-root /input/run/histotyping --tiles-root /input/run/tiles \
			--output-root /output/cluster_tile_figures
	' bash "${supercluster_args[@]}"

for output in "${outputs[@]}"; do
	mv -nT -- "$staging/$output" "$run_root/$output"
	[[ ! -e "$staging/$output" ]] || fail "Figure output already exists: $run_root/$output"
	printf 'Saved figures in %s\n' "$run_root/$output"
done