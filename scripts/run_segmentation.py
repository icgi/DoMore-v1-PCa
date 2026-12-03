"""Set up and run the pinned tumour segmentation implementation."""

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess
import tempfile

import yaml

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs/segmentation.yaml"
EXTENSIONS = {".svs", ".ndpi", ".tiff"}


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


def setup(cfg, repo, commit, image, model):
    model.parent.mkdir(parents=True, exist_ok=True)
    if not model.exists():
        partial = model.with_suffix(".tar.part")
        run("curl", "-fL", "--retry", "3", "-o", str(partial), cfg["model"]["url"])
        verify_model(partial, cfg["model"]["md5"])
        partial.replace(model)
    verify_model(model, cfg["model"]["md5"])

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


def segment(scan, output, cache, image_id, model, commit, checksum, gpu):
    name = scan.stem.replace(".", "-")
    case_dir = output / name
    if case_dir.exists():
        raise FileExistsError(f"Use a fresh output directory: {case_dir}")

    print(f"Segmenting {scan.name}", flush=True)
    with tempfile.TemporaryDirectory(dir=cache) as scratch:
        run("docker", "run", "--rm", "--gpus", f"device={gpu}",
            "--ipc", "host", "--user", f"{os.getuid()}:{os.getgid()}",
            "-e", "HOME=/tmp",
            "-v", f"{scan}:/input/{scan.name}:ro",
            "-v", f"{model.parent}:/models:ro",
            "-v", f"{output}:/output",
            "-v", f"{scratch}:/cache",
            image_id, "python", "/workdir/full_scan_segmentation.py",
            f"/input/{scan.name}", "/output", "/cache",
            f"/models/{model.name}", "--gpu", "0", "--verbose")

    # The upstream script can catch errors without a non-zero exit code.
    for filename in ("result_probability_raw.png", "result_probability_smooth.png",
                     "result_segmentation.png"):
        path = case_dir / filename
        if not path.is_file() or path.stat().st_size < 24:
            raise RuntimeError(f"Segmentation output missing or empty: {path}")
        with path.open("rb") as f:
            if f.read(8) != b"\x89PNG\r\n\x1a\n":
                raise RuntimeError(f"Invalid PNG signature: {path}")

    metadata = {"scan": scan.name, "segmentation_commit": commit,
                "docker_image_id": image_id, "model_md5": checksum}
    (case_dir / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Mask: {case_dir / 'result_segmentation.png'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--setup", action="store_true")
    parser.add_argument("--input", nargs="+")
    parser.add_argument("--output", type=Path)
    parser.add_argument("--cache", type=Path)
    parser.add_argument("--gpu", type=int, default=0)
    args = parser.parse_args()
    if not args.setup and not args.input:
        parser.error("--input is required unless using --setup")
    if args.gpu < 0:
        parser.error("--gpu must be non-negative")

    cfg = yaml.safe_load(CONFIG.read_text())
    repo, commit, image, model = get_context(cfg, initialize=args.setup)
    if args.setup:
        setup(cfg, repo, commit, image, model)
        return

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
        if (output / scan.stem.replace(".", "-")).exists():
            raise FileExistsError(f"Output already exists for {scan.name}")
    for scan in scans:
        segment(scan, output, cache, image_id, model, commit, cfg["model"]["md5"], args.gpu)


if __name__ == "__main__":
    main()
