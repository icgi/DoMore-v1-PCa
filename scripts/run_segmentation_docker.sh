#!/usr/bin/env bash
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
SUBMODULE=external/automatic-tumour-segmentation-in-WSIs
MODEL_DIR="$ROOT/models/segmentation"
CACHE_DIR="$ROOT/cache/segmentation"
MOUNTS=()

fail() {
    printf 'Segmentation: %s\n' "$*" >&2
    exit 1
}

usage() {
    printf '%s\n' 'Usage: bash scripts/run_segmentation_docker.sh --input WSI_OR_DIR [WSI_OR_DIR ...] --output DIR [--cache DIR] [--gpu INDEX]'
}

pinned_revision() {
    local entry mode kind revision
    entry=$(git -C "$ROOT" ls-tree HEAD -- "$SUBMODULE")
    read -r mode kind revision _ <<< "$entry"
    [[ "$mode" == 160000 && "$kind" == commit && -n "$revision" ]] ||
        fail 'Commit the segmentation submodule first.'
    printf '%s\n' "$revision"
}

image_revision() {
    docker image inspect --format '{{index .Config.Labels "org.opencontainers.image.revision"}}' "$1"
}

standalone_image_id() {
    local info image_id revision
    info=$(docker image inspect --format '{{.Id}} {{index .Config.Labels "org.opencontainers.image.revision"}}' "$IMAGE") ||
        fail 'Cannot inspect the standalone image. Run bash scripts/setup_segmentation.sh --docker-only.'
    read -r image_id revision <<< "$info"
    [[ "$image_id" =~ ^sha256:[a-f0-9]{64}$ && "$revision" == "$REVISION" ]] ||
        fail "Standalone image does not match segmentation revision $REVISION. Rerun Docker-only setup."
    printf '%s\n' "$image_id"
}

bind_mount() {
    local source=${1//\"/\"\"} target=${2//\"/\"\"} mode=${3:-}
    MOUNTS+=(--mount "type=bind,\"source=$source\",\"target=$target\"${mode:+,$mode}")
}

setup_image() {
    local repo="$ROOT/$SUBMODULE" head status base_revision image_id
    if [[ ! -f "$repo/full_scan_segmentation.py" ]]; then
        git -C "$ROOT" submodule update --init --recursive -- "$SUBMODULE"
    fi
    head=$(git -C "$repo" rev-parse HEAD)
    status=$(git -C "$repo" status --porcelain)
    [[ "$head" == "$REVISION" && -z "$status" ]] ||
        fail 'Commit and pin the clean segmentation submodule before running setup.'

    if base_revision=$(image_revision "$BASE_IMAGE" 2>/dev/null); then
        [[ "$base_revision" == "$REVISION" ]] || fail "Base image $BASE_IMAGE has an unexpected revision label."
    else
        git -C "$repo" archive --format=tar "$REVISION" |
            docker build --tag "$BASE_IMAGE" --label "org.opencontainers.image.revision=$REVISION" -
    fi
    tar -c -f - -C "$ROOT" Dockerfile.segmentation configs/segmentation.yaml \
        scripts/run_segmentation.py scripts/segmentation_container.py |
        docker build --file Dockerfile.segmentation --build-arg "SEGMENTATION_BASE=$BASE_IMAGE" \
            --label "org.opencontainers.image.revision=$REVISION" --tag "$IMAGE" -
    image_id=$(standalone_image_id)

    mkdir -p -- "$MODEL_DIR"
    bind_mount "$(realpath -e -- "$MODEL_DIR")" /models
    docker run --rm --pull never --user "$(id -u):$(id -g)" -e HOME=/tmp \
        "${MOUNTS[@]}" "$image_id" --setup-model
    printf 'Ready: %s (%s)\n' "$IMAGE" "$image_id"
}

run_segmentation() {
    local output='' cache=$CACHE_DIR gpu=0 input resolved scan source target image_id
    local -a inputs=() scans=() container_inputs=()
    while (($#)); do
        case "$1" in
            --input)
                shift
                (($#)) && [[ "$1" != -* ]] || fail '--input requires at least one file or directory.'
                while (($#)) && [[ "$1" != -* ]]; do
                    inputs+=("$1")
                    shift
                done
                ;;
            --output|--cache|--gpu)
                (($# >= 2)) && [[ -n "$2" && "$2" != -* ]] || fail "$1 requires a value."
                case "$1" in
                    --output) output=$2 ;;
                    --cache) cache=$2 ;;
                    --gpu) gpu=$2 ;;
                esac
                shift 2
                ;;
            -h|--help) usage; return ;;
            *) fail "Unknown argument: $1. See --help." ;;
        esac
    done
    ((${#inputs[@]})) && [[ -n "$output" ]] || fail '--input and --output are required. See --help.'
    [[ "$gpu" =~ ^(0|[1-9][0-9]*)$ ]] || fail '--gpu must be a non-negative GPU index.'

    local LC_ALL=C
    shopt -s nullglob dotglob
    for input in "${inputs[@]}"; do
        resolved=$(realpath -e -- "$input") || fail "Unsupported or missing WSI: $input"
        input=$resolved
        if [[ -d "$input" ]]; then
            for scan in "$input"/*; do
                case "$scan" in
                    *.svs|*.ndpi|*.tiff) [[ ! -f "$scan" ]] || scans+=("$scan") ;;
                esac
            done
        else
            case "$input" in
                *.svs|*.ndpi|*.tiff) [[ -f "$input" ]] || fail "Unsupported or missing WSI: $input" ;;
                *) fail "Unsupported or missing WSI: $input" ;;
            esac
            scans+=("$input")
        fi
    done
    ((${#scans[@]})) || fail 'No supported WSIs found.'
    for scan in "${scans[@]}"; do
        source=$(realpath -e -- "$scan")
        target="/input/${#container_inputs[@]}/${scan##*/}"
        bind_mount "$source" "$target" readonly
        container_inputs+=("$target")
    done

    REVISION=$(pinned_revision)
    IMAGE="domore-v1-pca-segmentation-standalone:$REVISION"
    image_id=$(standalone_image_id)
    [[ -d "$MODEL_DIR" ]] || fail 'Model directory is missing. Run Docker-only setup first.'
    mkdir -p -- "$output" "$cache"
    bind_mount "$(realpath -e -- "$MODEL_DIR")" /models readonly
    bind_mount "$(realpath -e -- "$output")" /output
    bind_mount "$(realpath -e -- "$cache")" /cache
    exec docker run --rm --init --pull never --network none --gpus "device=$gpu" \
        --ipc host --user "$(id -u):$(id -g)" -e HOME=/tmp -e PYTHONUNBUFFERED \
        "${MOUNTS[@]}" "$image_id" --revision "$REVISION" --image-id "$image_id" --input "${container_inputs[@]}"
}

if [[ ${1:-} == --setup ]]; then
    (($# == 1)) || fail 'Docker-only setup takes no extra arguments.'
    REVISION=$(pinned_revision)
    BASE_IMAGE="domore-v1-pca-segmentation:$REVISION"
    IMAGE="domore-v1-pca-segmentation-standalone:$REVISION"
    setup_image
else
    run_segmentation "$@"
fi