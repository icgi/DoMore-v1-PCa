"""Set up and run the pinned tumour segmentation implementation."""

import argparse
from contextlib import nullcontext
import hashlib
import json
import math
import os
from pathlib import Path
import shutil
import struct
import subprocess
import tempfile
import time

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/segmentation.yaml"
FAST_MERGE_PATCH = ROOT / "patches/segmentation-fast-merge.patch"
TILING_PROFILE_PATCH = ROOT / "patches/segmentation-tiling-profile.patch"
TILING_DIRECT_PATCH = ROOT / "patches/segmentation-tiling-direct.patch"
TILING_REGION_PATCH = ROOT / "patches/segmentation-region-profile.patch"
TILING_DISPATCH_PATCH = ROOT / "patches/segmentation-tiling-dispatch.patch"
CONTAINER_PYTHON = "/opt/conda/bin/python"
CONTAINER_PATH = "/usr/local/.cargo/bin:/opt/conda/bin:/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
SEGMENTATION_SCRIPT = Path("full_scan_segmentation.py")
TILING_SCRIPT = Path("preprocess/scan_tiling/perform_tiling.py")
TILING_REGION_SCRIPT = Path("common/scan_utils.py")
TILING_DISPATCH_SCRIPT = Path("preprocess/scan_tiling/parallel_tiling.py")
EXTENSIONS = {".svs", ".ndpi", ".tiff"}

TILING_ONLY_COMMAND = """\
from pathlib import Path
import sys
from full_scan_segmentation import (
    Config, Paths, check_tile_existence, check_tile_grid, common_utils, copy_scan, tile_scan,
)

scan, output, cache = map(Path, sys.argv[1:])
common_utils.setup_logging(True)
paths = Paths(scan, output, Path('/unused-model.tar'), cache)
copy_scan(paths)
tile_scan(paths, Config(True, False, 0))
folder = paths.scan_tiles / paths.scan_name
if (not any(folder.glob('*.jpg')) or not check_tile_existence(folder, paths.scan_tile_list, True)
        or not check_tile_grid(folder, True)):
    raise RuntimeError(f'Tiling did not produce a complete tile grid: {folder}')
"""


def run(*args, **kwargs):
    return subprocess.run(args, check=True, **kwargs)


def git(repo, *args):
    return subprocess.check_output(
        ["git", "-C", str(repo), *args], text=True
    ).strip()


def get_context(cfg, initialize=False):
    rel = cfg["repository"]
    repo = ROOT / rel
    entry = git(ROOT, "ls-tree", "HEAD", "--", rel).split()
    if len(entry) < 3 or entry[0] != "160000":
        raise RuntimeError("Commit the segmentation submodule first.")
    commit = entry[2]

    if initialize and not (repo / "full_scan_segmentation.py").is_file():
        run("git", "-C", str(ROOT), "submodule", "update", "--init", "--recursive", "--", rel)
    if not (repo / "full_scan_segmentation.py").is_file():
        raise RuntimeError("Submodule missing. Run the setup script.")
    if git(repo, "rev-parse", "HEAD") != commit or git(repo, "status", "--porcelain"):
        raise RuntimeError("Commit and pin the clean segmentation submodule before running.")

    image = f'{cfg["image"]}:{commit}'
    model = ROOT / cfg["model"]["path"]
    return repo, commit, image, model


def md5(path):
    digest = hashlib.md5()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_model(path, expected):
    if not path.is_file() or md5(path) != expected:
        raise RuntimeError(f"Missing model or checksum mismatch: {path}")


def setup_model(model, url, checksum):
    model.parent.mkdir(parents=True, exist_ok=True)
    if not model.exists():
        partial = model.with_suffix(".tar.part")
        run("curl", "-fL", "--retry", "3", "-o", str(partial), url)
        verify_model(partial, checksum)
        partial.replace(model)
    verify_model(model, checksum)


def setup(cfg, repo, commit, image, model):
    setup_model(model, cfg["model"]["url"], cfg["model"]["md5"])

    # Build using committed files only, not the local working tree.
    with tempfile.TemporaryFile() as archive:
        run("git", "-C", str(repo), "archive", "--format=tar", commit, stdout=archive)
        archive.seek(0)
        run("docker", "build", "-t", image, "--label",
            f"org.opencontainers.image.revision={commit}", "-", stdin=archive)
    print(f"Ready: {image}")


def collect_scans(inputs):
    scans = []
    for value in inputs:
        path = Path(value).expanduser().resolve()
        if path.is_dir():
            scans.extend(sorted(p for p in path.iterdir()
                                if p.is_file() and p.suffix in EXTENSIONS))
        elif path.is_file() and path.suffix in EXTENSIONS:
            scans.append(path)
        else:
            raise ValueError(f"Unsupported or missing WSI: {path}")
    if not scans:
        raise ValueError("No supported WSIs found.")
    names = [scan.stem.replace(".", "-") for scan in scans]
    if len(names) != len(set(names)):
        raise ValueError("Duplicate scan names after normalisation.")
    return scans


def prepare_source_patch(repo, commit, scratch, relative, patch_file, *additional_patches):
    script = scratch / relative
    script.parent.mkdir(parents=True, exist_ok=True)
    patch_files = (patch_file, *additional_patches)
    try:
        with script.open("wb") as source:
            run("git", "-C", str(repo), "show", f"{commit}:{relative}", stdout=source)
        env = dict(os.environ, GIT_CEILING_DIRECTORIES=str(scratch.parent))
        for patch_file in patch_files:
            run("git", "apply", "--whitespace=error", str(patch_file), cwd=scratch, env=env)
    except subprocess.CalledProcessError as error:
        raise RuntimeError(f"Cannot apply {patch_file.name} to segmentation revision {commit}") from error
    return script


def prepare_fast_merge(repo, commit, scratch):
    return prepare_source_patch(repo, commit, scratch, SEGMENTATION_SCRIPT, FAST_MERGE_PATCH)


def require_fresh_case(case_dir):
    if case_dir.exists() or case_dir.is_symlink():
        raise FileExistsError(f"Use a fresh output directory: {case_dir}")


def geometry_size(case_dir):
    path = case_dir / "downsampled_scan" / f"{case_dir.name}.json"
    positive = ("target_width", "target_height", "lvl0_width", "lvl0_height", "lvl0_mpp-x", "lvl0_mpp-y")
    try:
        grid = json.loads(path.read_text(encoding="utf-8"))
        for key in (*positive, "lvl0_start_col", "lvl0_start_row"):
            value = grid[key]
            if type(value) not in (int, float) or not math.isfinite(value) or (key in positive and value <= 0):
                raise ValueError(f"Invalid geometry field: {key}")
    except (OSError, ValueError, KeyError, TypeError, OverflowError) as error:
        raise RuntimeError(f"Missing or invalid segmentation geometry: {path}") from error
    return grid["target_width"], grid["target_height"]


def verify_png_outputs(case_dir, mask_size=None):
    # The upstream script can catch errors without a non-zero exit code.
    for filename in ("result_probability_raw.png", "result_probability_smooth.png", "result_segmentation.png"):
        path = case_dir / filename
        if not path.is_file() or path.stat().st_size < 24:
            raise RuntimeError(f"Segmentation output missing or empty: {path}")
        with path.open("rb") as f:
            header = f.read(24)
        if not header.startswith(b"\x89PNG\r\n\x1a\n"):
            raise RuntimeError(f"Invalid PNG signature: {path}")
        if mask_size is not None:
            if len(header) != 24 or header[8:16] != b"\x00\x00\x00\rIHDR":
                raise RuntimeError(f"Invalid PNG header: {path}")
            if filename == "result_segmentation.png" and struct.unpack(">II", header[16:24]) != mask_size:
                raise RuntimeError(f"Mask dimensions do not match the segmentation geometry: {path}")


def segment(scan, output, cache, image_id, model, commit, checksum, gpu, *, merge_script=None, stage_output=False,
        tiling_script=None, tiling_region=None, tiling_only=False, tiling_dispatch=None, tiling_read_workers=None,
        direct_tiling=False):
    name = scan.stem.replace(".", "-")
    case_dir = output / name
    require_fresh_case(case_dir)

    if direct_tiling and (not tiling_only or tiling_read_workers not in (1, 2)):
        raise ValueError("Direct tiling requires tiling-only mode and one or two readers")
    if (tiling_script is None) != (tiling_region is None):
        raise ValueError("Tiling profiling requires the tiler and region source overlays")
    reader_env = ()
    if tiling_read_workers is not None:
        if tiling_script is None or tiling_dispatch is None:
            raise ValueError("Experimental tiling readers require the profiling and dispatch overlays")
        reader_env = ("-e", f"DOMORE_TILING_READ_WORKERS={tiling_read_workers}")
    overlay_mounts = []
    for script, relative in ((merge_script, SEGMENTATION_SCRIPT), (tiling_script, TILING_SCRIPT),
                             (tiling_region, TILING_REGION_SCRIPT),
                             (tiling_dispatch, TILING_DISPATCH_SCRIPT)):
        if script is not None:
            overlay_mounts.extend(("-v", f"{script}:/workdir/{relative}:ro"))
    container_paths = (f"/input/{scan.name}", "/output", "/cache")
    if tiling_only:
        runtime = ("--network", "none", "--workdir", "/workdir")
        model_mount = ()
        command = (CONTAINER_PYTHON, "-c", TILING_ONLY_COMMAND, *container_paths)
    else:
        runtime = ("--gpus", f"device={gpu}")
        model_mount = ("-v", f"{model.parent}:/models:ro")
        command = (CONTAINER_PYTHON, f"/workdir/{SEGMENTATION_SCRIPT}", *container_paths,
                   f"/models/{model.name}", "--gpu", "0", "--verbose")
    unbuffered = "PYTHONUNBUFFERED=1" if tiling_only or tiling_script is not None else "PYTHONUNBUFFERED"
    batch_label = os.environ.get("DOMORE_PIPELINE_BATCH_LABEL")
    labels = ("--label", batch_label) if batch_label else ()
    print(f"{'Tiling' if tiling_only else 'Segmenting'} {scan.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        docker_cache, docker_output = Path(scratch), output
        if stage_output:
            docker_cache = Path(scratch) / "cache"
            docker_output = Path(scratch) / "output"
            docker_cache.mkdir()
            docker_output.mkdir()
        run("docker", "run", "--rm", *labels, *runtime,
            "--ipc", "host", "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp", "-e", f"PATH={CONTAINER_PATH}", "-e", unbuffered, *reader_env,
            "-v", f"{scan}:{container_paths[0]}:ro",
            *model_mount,
            "-v", f"{docker_output}:/output",
            "-v", f"{docker_cache}:/cache",
            *overlay_mounts, image_id, *command)

        work_case = docker_output / name
        metadata = {"scan": scan.name, "segmentation_commit": commit, "docker_image_id": image_id}
        if tiling_only:
            metadata["tiling_only"] = True
        else:
            verify_png_outputs(work_case, geometry_size(work_case) if stage_output else None)
            metadata["model_md5"] = checksum
        if merge_script:
            metadata.update(merge_mode="rename", entrypoint_sha256=hashlib.sha256(merge_script.read_bytes()).hexdigest())
        if tiling_script is not None and tiling_region is not None:
            metadata.update(tiling_profile_sha256=hashlib.sha256(tiling_script.read_bytes()).hexdigest(),
                            tiling_region_sha256=hashlib.sha256(tiling_region.read_bytes()).hexdigest())
        if tiling_dispatch is not None and tiling_read_workers is not None:
            metadata.update(tiling_read_workers=tiling_read_workers,
                            tiling_dispatch_sha256=hashlib.sha256(tiling_dispatch.read_bytes()).hexdigest())
        if direct_tiling:
            metadata["tiling_mode"] = "direct"
        if stage_output:
            metadata["output_mode"] = "staged"
        (work_case / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")

        if stage_output:
            started = time.monotonic()
            print("Copying staged segmentation to the output directory", flush=True)
            with tempfile.TemporaryDirectory(dir=output, prefix=".segmentation-") as publishing:
                complete = Path(publishing) / name
                shutil.copytree(work_case, complete, symlinks=True)
                require_fresh_case(case_dir)
                complete.rename(case_dir)
            print(f"Staged segmentation published in {time.monotonic() - started:.1f}s", flush=True)
    if tiling_only:
        print(f"Tile list: {case_dir / 'scan_tiles/tile_paths.csv'}", flush=True)
    else:
        print(f"Mask: {case_dir / 'result_segmentation.png'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--setup", action="store_true")
    mode.add_argument("--tiling-only", action="store_true", help="Create the 1 MPP tiles without a GPU or model")
    parser.add_argument("--input", nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path, help="Root for temporary WSI cache and optional staged output")
    parser.add_argument("--fast-merge", action="store_true", help="Rename the merge input instead of copying it")
    parser.add_argument("--stage-output", action="store_true", help="Write intermediates to --cache before publishing")
    parser.add_argument("--profile-tiling", action="store_true", help="Report 1 MPP tiling timings and buffer size")
    parser.add_argument("--tiling-read-workers", type=int, choices=(1, 2),
                        help="Experimental 1 MPP reader count for validation (enables profiling; requires --output)")
    parser.add_argument("--direct-tiling", action="store_true",
                        help="Benchmark final-tile reads; requires --tiling-only and --tiling-read-workers")
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not args.setup and not args.input:
        parser.error("--input is required unless using --setup")
    if args.stage_output and args.cache is None:
        parser.error("--stage-output requires an explicit --cache path")
    if args.tiling_only and (args.output is None or args.fast_merge):
        parser.error("--tiling-only requires --output and cannot be combined with --fast-merge")
    if args.tiling_read_workers is not None and (args.setup or args.output is None):
        parser.error("--tiling-read-workers requires an explicit --output and cannot be used with --setup")
    if args.direct_tiling and (not args.tiling_only or args.tiling_read_workers is None):
        parser.error("--direct-tiling requires --tiling-only and --tiling-read-workers")
    if args.gpu < 0:
        parser.error("--gpu must be non-negative")

    cfg = yaml.safe_load(CONFIG.read_text())
    repo, commit, image, model = get_context(cfg, initialize=args.setup)
    if args.setup:
        setup(cfg, repo, commit, image, model)
        return

    if not args.tiling_only:
        verify_model(model, cfg["model"]["md5"])
    image_id = subprocess.check_output(
        ["docker", "image", "inspect", "--format", "{{.Id}}", image], text=True
    ).strip()
    output = (args.output or ROOT / cfg["output"]).resolve()
    cache = (args.cache or ROOT / cfg["cache"]).resolve()
    output.mkdir(parents=True, exist_ok=True)
    cache.mkdir(parents=True, exist_ok=True)
    scans = collect_scans(args.input)
    for scan in scans:
        require_fresh_case(output / scan.stem.replace(".", "-"))
    profile_tiling = args.profile_tiling or args.tiling_read_workers is not None
    overlay_context = tempfile.TemporaryDirectory(dir=cache) if args.fast_merge or profile_tiling else nullcontext()
    with overlay_context as scratch:
        merge_script = tiling_script = tiling_region = tiling_dispatch = None
        if scratch is not None:
            if args.fast_merge:
                merge_script = prepare_fast_merge(repo, commit, Path(scratch))
            if profile_tiling:
                direct_patches = (TILING_DIRECT_PATCH,) if args.direct_tiling else ()
                tiling_script = prepare_source_patch(
                    repo, commit, Path(scratch), TILING_SCRIPT, TILING_PROFILE_PATCH, *direct_patches
                )
                tiling_region = prepare_source_patch(repo, commit, Path(scratch), TILING_REGION_SCRIPT, TILING_REGION_PATCH)
            if args.tiling_read_workers is not None:
                tiling_dispatch = prepare_source_patch(
                    repo, commit, Path(scratch), TILING_DISPATCH_SCRIPT, TILING_DISPATCH_PATCH
                )
        for scan in scans:
            segment(scan, output, cache, image_id, model, commit, cfg["model"]["md5"], args.gpu,
                    merge_script=merge_script, stage_output=args.stage_output,
                    tiling_script=tiling_script, tiling_region=tiling_region, tiling_only=args.tiling_only,
                    tiling_dispatch=tiling_dispatch, tiling_read_workers=args.tiling_read_workers,
                    direct_tiling=args.direct_tiling)


if __name__ == "__main__":
    main()
