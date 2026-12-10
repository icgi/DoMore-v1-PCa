"""Run DoMore-v1-PCa from H&E whole-slide images to a patient prognosis report."""

import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory
import time


ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
STAINTOOLS = ROOT / "external/staintools"
MODEL_DIR = Path("models/inference")
RESOLUTIONS = ("LOWRES", "HIGHRES")
TF_IMAGE = "nvcr.io/nvidia/tensorflow@sha256:7895614efa7e106e67027d89f3ebff8d605c2650283bc2ca23fce456cebbd129"
TF_CACHED_IMAGE = "sha256:6dfd945c07a4ada5b5c90c888c8d15e0b7e13cb0659acd8c86771a43ec6b4a5b"


class StageError(RuntimeError):
    def __init__(self, message, returncode):
        super().__init__(message)
        self.returncode = returncode


def log_status(log, message, *, echo=True):
    timestamp = datetime.now().astimezone().isoformat(timespec="seconds")
    line = f"[{timestamp}] {message}"
    print(line, file=log, flush=True)
    if echo:
        print(line, flush=True)


def run_stage(label, *command, log, env=None):
    started = time.monotonic()
    log_status(log, f"{label} started")
    child_env = {**(os.environ if env is None else env), "PYTHONUNBUFFERED": "1"}
    try:
        with subprocess.Popen(command, cwd=ROOT, env=child_env, stdout=subprocess.PIPE,
                              stderr=subprocess.STDOUT, encoding="utf-8", errors="replace") as process:
            assert process.stdout is not None
            try:
                for line in process.stdout:
                    line = line.rstrip("\n")
                    print(line, file=log, flush=True)
                    print(line, flush=True)
                returncode = process.wait()
            except BaseException:
                if process.poll() is None:
                    process.terminate()
                    try:
                        process.wait(timeout=5)
                    except subprocess.TimeoutExpired:
                        process.kill()
                raise
    except OSError as error:
        raise RuntimeError(f"{label} failed: {error}") from error
    elapsed = time.monotonic() - started
    if returncode:
        raise StageError(f"{label} failed (exit code {returncode}) after {elapsed:.1f}s.", returncode)
    log_status(log, f"{label} completed in {elapsed:.1f}s")


def inference_image():
    cached = subprocess.run(["docker", "image", "inspect", TF_CACHED_IMAGE],
                            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    return TF_CACHED_IMAGE if cached.returncode == 0 else TF_IMAGE


def normalize_tiles(interpreter, output, cases, resolution, log):
    tiling = output / "tiling"
    stains = output / "normalization/stains"
    normalized = output / "normalization/tiles"
    raw_tiles = {
        case: {path.name for path in (tiling / case / resolution).glob("*.png") if path.is_file()}
        for case in cases
    }
    for case, names in raw_tiles.items():
        if not names:
            raise ValueError(f"No {resolution} tiles extracted for {case}.")

    config_path = output / f"normalization_{resolution.lower()}.json"
    config = json.loads((ROOT / "configs" / config_path.name).read_text(encoding="utf-8"))
    config.update(base_tile_dir=str(tiling), base_stain_dir=str(stains),
                  base_normalized_tile_dir=str(normalized))
    config_path.write_text(json.dumps(config, indent=4) + "\n", encoding="utf-8")
    env = {**os.environ, "PYTHONPATH": str(STAINTOOLS)}
    run_stage(f"Estimate {resolution} stains", interpreter, "-B",
              STAINTOOLS / "scripts/calc_case_tile_stains_edited.py",
              "--config", config_path, "--skip_confirmation", log=log, env=env)
    for case in cases:
        if not (stains / case / resolution / "stain_data_macenko.json").is_file():
            raise ValueError(f"Missing {resolution} stain estimates for {case}.")

    run_stage(f"Normalize {resolution} tiles", interpreter, "-B",
              STAINTOOLS / "scripts/normalize_tiles_by_case_edited.py",
              "--config", config_path, "--skip_confirmation", log=log, env=env)
    folders = [normalized / "macenko" / case / resolution for case in cases]
    for case, folder in zip(cases, folders):
        names = {path.name for path in folder.glob("*.png") if path.is_file()}
        if names != raw_tiles[case]:
            raise ValueError(f"Normalized {resolution} tiles do not match extracted tiles for {case}.")
    return folders


def publish_patient_tiles(output, cases, normalized_folders):
    destination = output / "tiles"
    if destination.exists() or destination.is_symlink():
        raise FileExistsError(f"Combined tile directory already exists: {destination}")

    width = max(3, len(str(len(cases))))
    scans = {f"scan_{index:0{width}d}": case for index, case in enumerate(cases, 1)}
    with TemporaryDirectory(dir=output, prefix=".tiles-") as staging:
        combined = Path(staging) / destination.name
        for resolution, folders in normalized_folders.items():
            raw = combined / "raw" / resolution
            normalized = combined / "normalized" / resolution
            raw.mkdir(parents=True)
            normalized.mkdir(parents=True)
            for (prefix, case), normalized_input in zip(scans.items(), folders):
                raw_input = output / "tiling" / case / resolution
                for tile in normalized_input.glob("*.png"):
                    if tile.is_file():
                        name = f"{prefix}__{tile.name}"
                        os.link(raw_input / tile.name, raw / name)
                        os.link(tile, normalized / name)
        (combined / "scan_index.json").write_text(json.dumps(scans, indent=4) + "\n", encoding="utf-8")
        combined.rename(destination)
    return destination


def run_pipeline(args):
    slides = [path.expanduser().resolve() for path in args.input]
    cases = [slide.stem.replace(".", "-") for slide in slides]
    if not all(slide.is_file() for slide in slides) or len(set(cases)) != len(cases):
        raise ValueError("Provide existing slide files with distinct case names.")
    output = args.output.expanduser().absolute()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Use a new pipeline output directory: {output}")
    output.mkdir(parents=True, exist_ok=False)

    log_path = output / "pipeline.log"
    log_fd = os.open(log_path, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600)
    with os.fdopen(log_fd, "w", encoding="utf-8") as log:
        started = time.monotonic()
        log_status(log, f"Pipeline started; log: {log_path}")
        try:
            run_stages(args, slides, cases, output, log)
        except KeyboardInterrupt:
            log_status(log, f"Pipeline interrupted after {time.monotonic() - started:.1f}s")
            raise
        except Exception as error:
            log_status(log, f"Pipeline failed after {time.monotonic() - started:.1f}s: {error}", echo=False)
            raise
        log_status(log, f"Pipeline completed in {time.monotonic() - started:.1f}s; report: {output / 'prognosis.csv'}")


def archive_segmentation_artifacts(segmentation, cases):
    archive = segmentation / ".artifacts"
    archive.mkdir()
    for case in cases:
        details = archive / case
        details.mkdir()
        for artifact in list((segmentation / case).iterdir()):
            if artifact.name not in ("result_segmentation.png", "segmentation_overlay.png"):
                artifact.rename(details / artifact.name)
    return archive


def run_stages(args, slides, cases, output, log):
    segmentation = output / "segmentation"
    segmentation_options = []
    if args.segmentation_fast_merge:
        segmentation_options.append("--fast-merge")
    if args.segmentation_scratch is not None:
        scratch = args.segmentation_scratch.expanduser().resolve()
        segmentation_options.extend(("--cache", scratch, "--stage-output"))
    if args.segmentation_profile_tiling:
        segmentation_options.append("--profile-tiling")
    if args.segmentation_tiling_read_workers is not None:
        segmentation_options.extend(("--tiling-read-workers", str(args.segmentation_tiling_read_workers)))
    run_stage("Segment slides", args.segmentation_python, "-B", SCRIPTS / "run_segmentation.py",
              "--input", *slides, "--output", segmentation, "--gpu", str(args.gpu), *segmentation_options, log=log)
    run_stage("Extract 10x and 40x tiles", args.tiling_python, "-B", SCRIPTS / "plan_tiles.py",
              "--input", *(segmentation / case for case in cases), "--slides", *slides,
              "--output", output / "tiling", "--resolution", "BOTH", "--segmentation-overlay", log=log)
    archive = archive_segmentation_artifacts(segmentation, cases)
    log_status(log, f"Segmentation supporting files retained in {archive}")

    manifests = {}
    normalized_folders = {}
    for resolution in RESOLUTIONS:
        folders = normalize_tiles(args.normalization_python, output, cases, resolution, log)
        normalized_folders[resolution] = folders
        manifest = output / f"patients_{resolution.lower()}.json"
        patients = [{"UnitKey": args.unit_key, "ScanPaths": [path.relative_to(output).as_posix() for path in folders]}]
        manifest.write_text(json.dumps(patients, indent=4) + "\n", encoding="utf-8")
        manifests[resolution] = manifest.name

    tiles = publish_patient_tiles(output, cases, normalized_folders)
    log_status(log, f"Combined patient tiles written to {tiles}")

    image = inference_image()
    batch_label = os.environ.get("DOMORE_PIPELINE_BATCH_LABEL")
    labels = ("--label", batch_label) if batch_label else ()
    for resolution in RESOLUTIONS:
        run_stage(f"Run {resolution} inference", "docker", "run", "--rm", *labels, "--network", "none",
                  "--gpus", f"device={args.gpu}", "--user", f"{os.getuid()}:{os.getgid()}",
                  "-e", "HOME=/tmp", "-e", "TF_CUDNN_USE_AUTOTUNE=0", "-e", "PYTHONUNBUFFERED=1",
                  "-v", f"{ROOT}:/pipeline:ro", "-v", f"{output}:/out", "-w", "/pipeline",
                  "--entrypoint", "python3", image, "-B", "scripts/run_inference.py",
                  "-i", f"/out/{manifests[resolution]}", "-t", MODEL_DIR / resolution / "ensemble.pb",
                  "-g", "0", "-b", str(args.batch_size), "-o", f"/out/inference/{resolution}", log=log)

    run_stage("Summarize prognosis", sys.executable, "-B", SCRIPTS / "summarize_prognosis.py",
              "--lowres", output / "inference/LOWRES", "--highres", output / "inference/HIGHRES",
              "--output", output / "prognosis.csv", log=log)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True, help="WSI files from one patient")
    parser.add_argument("--unit-key", required=True, help="Explicit patient identifier")
    parser.add_argument("--output", type=Path, required=True, help="New directory for all stage outputs")
    parser.add_argument("--gpu", type=int, default=0, help="Host GPU index")
    parser.add_argument("--batch-size", type=int, default=2, help="Inference batch size")
    parser.add_argument("--segmentation-fast-merge", action="store_true",
                        help="Rename the segmentation merge input instead of copying it")
    parser.add_argument("--segmentation-scratch", type=Path,
                        help="Stage segmentation intermediates under this local scratch directory")
    parser.add_argument("--segmentation-profile-tiling", action="store_true",
                        help="Log separate timings for 1 MPP segmentation tiling phases")
    parser.add_argument("--segmentation-tiling-read-workers", type=int, choices=(1, 2),
                        help="Select experimental 1 MPP segmentation readers for validation (enables profiling)")
    venv_root = Path.home() / ".venvs"
    interpreters = {
        "segmentation": Path(os.environ.get("DOMORE_VENV_DIR") or venv_root / "domore-v1-pca"),
        "tiling": venv_root / "domore-tiling",
        "normalization": venv_root / "domore-normalization",
    }
    for stage, environment in interpreters.items():
        parser.add_argument(f"--{stage}-python", type=Path, default=environment / "bin/python")
    args = parser.parse_args()
    if not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", args.unit_key):
        parser.error("--unit-key must be a filename-safe patient identifier.")
    if args.gpu < 0 or args.batch_size < 1:
        parser.error("GPU index must be non-negative and batch size must be positive.")
    for stage in interpreters:
        option = f"{stage}_python"
        interpreter = getattr(args, option).expanduser().absolute()
        if not interpreter.is_file() or not os.access(interpreter, os.X_OK):
            parser.error(f"Set up the {stage} environment or pass --{stage}-python: {interpreter}")
        setattr(args, option, interpreter)
    for resolution in RESOLUTIONS:
        model = ROOT / MODEL_DIR / resolution / "ensemble.pb"
        if not model.is_file():
            parser.error(f"Missing frozen DoMore-v1-PCa ensemble: {model}")

    try:
        run_pipeline(args)
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f"Pipeline error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()