"""Extract UNI v1 features from footprint-matched DoMore 20x tiles."""

import argparse
from hashlib import sha256
from importlib.metadata import version
import json
import os
from pathlib import Path
from platform import python_version
import re
import subprocess
from typing import NamedTuple


EXPORTED_PIXELS = {"LOWRES": 1024, "HIGHRES": 256}
UNI_BASE_PIXELS = 224
FEATURES = 1024
TILE_NAME = re.compile(r"tile_([0-9]{6,})_x(-?[0-9]+)_y(-?[0-9]+)\.png")
UNI_ARCHITECTURE = "vit_large_patch16_224"
UNI_MEAN = (0.485, 0.456, 0.406)
UNI_STD = (0.229, 0.224, 0.225)
DEFAULT_CHECKPOINT = Path(__file__).resolve().parent.parent / "models/uni/pytorch_model.bin"
DEFAULT_IMAGE = "sha256:038ddaf73f4b4fed69d913a4a3354b21c3b9cff3dfbc4419516c953d0bf2797e"
CONTAINER_TILES = Path("/tiles")
CONTAINER_OUTPUT = Path("/features")
CONTAINER_SCRIPT = "/domore_uni.py"
CONTAINER_CHECKPOINT = Path("/model/pytorch_model.bin")


class Tile(NamedTuple):
    path: Path
    tile_id: int
    col: int
    row: int


def read_tiles(directory, expected_count):
    tiles = []
    for path in directory.glob("*.png"):
        match = TILE_NAME.fullmatch(path.name)
        if not match or path.is_symlink() or not path.is_file():
            raise ValueError(f"Expected an original tile PNG in {directory}: {path.name}")
        tile_id, col, row = map(int, match.groups())
        if path.name != f"tile_{tile_id:06d}_x{col}_y{row}.png":
            raise ValueError(f"Noncanonical tile filename: {path}")
        tiles.append(Tile(path, tile_id, col, row))
    tiles.sort(key=lambda tile: tile.tile_id)
    if len(tiles) != expected_count:
        raise ValueError(f"Expected {expected_count} PNGs, found {len(tiles)} in {directory}")
    if any(tile.tile_id != index for index, tile in enumerate(tiles)):
        raise ValueError(f"Tile IDs must be unique and consecutive from zero in {directory}")
    return tiles


def load_groups(tiles_root, patient=None):
    index_path = tiles_root / "export_index.json"
    if not index_path.is_file() or index_path.is_symlink():
        raise ValueError(f"Missing a completed 20x export index: {index_path}")
    entries = json.loads(index_path.read_text(encoding="utf-8"))
    if not isinstance(entries, list) or not entries:
        raise ValueError(f"Expected a nonempty list of tile groups in {index_path}")

    keys, groups = set(), []
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid tile group in {index_path}")
        patient_id, case, grid = (entry.get(key) for key in ("patient_id", "case", "source_resolution"))
        if (not isinstance(patient_id, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", patient_id) or
                not isinstance(case, str) or case in ("", ".", "..") or Path(case).name != case or
                not isinstance(grid, str) or grid not in EXPORTED_PIXELS):
            raise ValueError(f"Invalid patient, case, or source grid in {index_path}")
        key = (patient_id, case, grid)
        relative_dir = Path(patient_id) / case / f"from_{grid}"
        if key in keys or entry.get("output_dir") != relative_dir.as_posix():
            raise ValueError(f"Duplicate or noncanonical tile group: {relative_dir}")
        keys.add(key)
        count = entry.get("tile_count")
        if (entry.get("output_pixels") != EXPORTED_PIXELS[grid] or entry.get("nominal_output_mpp") != 0.4796 or
                type(count) is not int or count < 1 or
                not isinstance(entry.get("source_plan"), str) or not entry["source_plan"]):
            raise ValueError(f"Unexpected size, sampling, count, or source plan for {relative_dir}")
        if patient is None or patient == patient_id:
            directory = tiles_root / relative_dir
            if not directory.is_dir() or directory.resolve() != directory:
                raise ValueError(f"Expected the original tile directory: {directory}")
            groups.append((entry, read_tiles(directory, count)))
    if not groups:
        raise ValueError(f"No tile groups for patient {patient} in {index_path}")
    return groups


def prepare_run(tiles_root, output_root, patient=None):
    tiles_root = tiles_root.expanduser().resolve()
    output_root = output_root.expanduser()
    if output_root.exists() or output_root.is_symlink():
        raise ValueError(f"Use a new UNI feature output directory: {output_root}")
    output_root = output_root.resolve()
    if tiles_root in output_root.parents:
        raise ValueError(f"UNI feature output must be outside the tile export: {output_root}")
    return tiles_root, output_root, load_groups(tiles_root, patient)


def describe_groups(groups):
    print(f"UNI v1 base image size: {UNI_BASE_PIXELS}x{UNI_BASE_PIXELS}", flush=True)
    for entry, tiles in groups:
        pixels = entry["output_pixels"]
        print(f"{entry['output_dir']}: {len(tiles)} tiles, model input {pixels}x{pixels} (no resize or crop)",
              flush=True)


def preprocess_batch(tiles, pixels, device, mean, std, *, dtype):
    import cv2
    import torch
    from torchvision.transforms import functional as transforms

    images = []
    for tile in tiles:
        image = cv2.imread(str(tile.path), cv2.IMREAD_UNCHANGED)
        if image is None or image.shape != (pixels, pixels, 3) or image.dtype.name != "uint8":
            raise ValueError(f"Expected a readable {pixels}x{pixels} 8-bit RGB tile: {tile.path}")
        rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        images.append(torch.tensor(rgb / 255, dtype=dtype).permute(2, 0, 1))
    batch = torch.stack(images).to(device)
    return transforms.normalize(batch, mean=mean, std=std)


def write_feature_group(path, entry, tiles, encode, batch_size, precision, tiles_root):
    import h5py
    import numpy as np

    dtype = np.float16 if precision == "half" else np.float32
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_suffix(".h5.partial")
    with h5py.File(partial, "x") as output:
        output.attrs.update({
            "extractor": "uni",
            "source_plan": entry["source_plan"],
            "source_resolution": entry["source_resolution"],
            "coord_space": "bounds-relative level-0 tile center (col, row)",
            "tile-folder-path": str(tiles_root / entry["output_dir"]),
        })
        output.create_dataset("tile_names", data=[tile.path.name for tile in tiles], dtype=h5py.string_dtype())
        output["tile_ids"] = [tile.tile_id for tile in tiles]
        output["coords"] = [(tile.col, tile.row) for tile in tiles]
        features = output.create_dataset("features", shape=(len(tiles), FEATURES), dtype=dtype)
        for start in range(0, len(tiles), batch_size):
            batch = tiles[start:start + batch_size]
            values = np.asarray(encode(batch, entry["output_pixels"]), dtype=dtype)
            if values.shape != (len(batch), FEATURES) or not np.isfinite(values).all():
                raise ValueError(f"Invalid UNI vectors for {entry['output_dir']} starting at tile {start}: "
                                 f"expected {len(batch)} finite vectors of length {FEATURES}, got {values.shape}")
            features[start:start + len(batch)] = values
    partial.rename(path)


def sha256_file(path):
    digest = sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def load_uni_model(checkpoint):
    import timm
    import torch

    model = timm.create_model(UNI_ARCHITECTURE, num_classes=0, init_values=1e-5, dynamic_img_size=True)
    model.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True), strict=True)
    return model


def run_worker(args, metadata):
    if (args.tiles_root != CONTAINER_TILES or args.output_root != CONTAINER_OUTPUT or
            Path.cwd() != CONTAINER_OUTPUT or any(CONTAINER_OUTPUT.iterdir())):
        raise ValueError("The UNI worker requires the launcher mounts and an empty feature directory")
    groups = load_groups(CONTAINER_TILES, args.patient)
    run_extraction(args, CONTAINER_TILES, CONTAINER_OUTPUT, groups, CONTAINER_CHECKPOINT, metadata)


def run_extraction(args, tiles_root, output_root, groups, checkpoint, metadata, *, create_output=False):
    import torch

    if not torch.cuda.is_available() or torch.cuda.device_count() != 1:
        raise RuntimeError("Expected exactly one visible CUDA GPU for UNI extraction")

    checkpoint_hash = sha256_file(checkpoint)
    if args.checkpoint_sha256 and checkpoint_hash != args.checkpoint_sha256:
        raise ValueError(f"UNI checkpoint SHA-256 mismatch (got {checkpoint_hash})")
    metadata.update({
        "checkpoint_sha256": checkpoint_hash,
        "extractor_sha256": sha256_file(Path(__file__)),
        "export_index_sha256": sha256_file(tiles_root / "export_index.json"),
        "architecture": UNI_ARCHITECTURE,
        "model_base_pixels": UNI_BASE_PIXELS,
        "python_version": python_version(),
        "packages": {name: version(name) for name in ("torch", "torchvision", "timm", "h5py", "opencv-python-headless")},
        "cuda_version": torch.version.cuda,
        "gpu_name": torch.cuda.get_device_name(0),
        "precision": args.precision,
        "batch_size": args.batch_size,
    })

    device = torch.device("cuda:0")
    dtype = torch.float16 if args.precision == "half" else torch.float32
    if create_output:
        output_root.mkdir(parents=True)
    model = load_uni_model(checkpoint).eval().to(device=device, dtype=dtype)

    def encode(tiles, pixels):
        with torch.inference_mode():
            batch = preprocess_batch(tiles, pixels, device, UNI_MEAN, UNI_STD, dtype=dtype)
            return model(batch).cpu().numpy()

    metadata["preprocessing"] = {"resize_lowres": None, "resize_highres": None, "crop": None,
                                 "augmentation": False, "dtype": "float16" if dtype == torch.float16 else "float32",
                                 "rgb_scale": "1/255", "mean": UNI_MEAN, "std": UNI_STD}
    exported = []
    for entry, tiles in groups:
        relative_path = Path(entry["output_dir"]).with_suffix(".h5")
        write_feature_group(output_root / relative_path, entry, tiles, encode, args.batch_size,
                            args.precision, Path(metadata["tiles_root"]))
        exported.append({**entry, "feature_file": relative_path.as_posix(),
                         "model_input_pixels": entry["output_pixels"],
                         "model_input_nominal_mpp": entry["nominal_output_mpp"]})
        print(f"{relative_path}: {len(tiles)} UNI features", flush=True)

    index = output_root / "feature_index.json"
    partial = index.with_suffix(".json.partial")
    with partial.open("x", encoding="utf-8") as stream:
        json.dump({**metadata, "extractor": "uni", "feature_dim": FEATURES, "groups": exported}, stream, indent=2)
        stream.write("\n")
    partial.rename(index)


def run_direct(args, tiles_root, output_root, groups):
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f"UNI v1 checkpoint not found: {checkpoint}. Mount pytorch_model.bin or pass --checkpoint.")
    metadata = {"runtime": "direct", "tiles_root": str(tiles_root),
                "export_index": str(tiles_root / "export_index.json"), "checkpoint_path": str(checkpoint)}
    base_image = os.environ.get("DOMORE_INTERPRETABILITY_BASE_IMAGE")
    if base_image:
        lock = Path(__file__).resolve().parents[1] / "requirements-interpretability.lock.txt"
        metadata.update({"base_image": base_image, "requirements_sha256": sha256_file(lock)})
    run_extraction(args, tiles_root, output_root, groups, checkpoint, metadata, create_output=True)
    print(f"Feature index: {output_root / 'feature_index.json'}", flush=True)


def local_image_id(image):
    inspected = subprocess.run(["docker", "image", "inspect", "--format", "{{.Id}}", image],
                               capture_output=True, text=True)
    digest = inspected.stdout.strip()
    if inspected.returncode or not re.fullmatch(r"sha256:[0-9a-f]{64}", digest):
        raise RuntimeError(f"UNI Docker image not found locally: {image!r}. Build or pull an image with the "
                           "UNI runtime and pass it with --image; no image is pulled automatically. "
                           f"{inspected.stderr.strip()}")
    return digest


def docker_command(args, tiles_root, output_root, checkpoint, image_id, metadata):
    command = ["docker", "run", "--rm", "--pull=never", "--network", "none", "--gpus", f"device={args.gpu}",
               "--user", f"{os.getuid()}:{os.getgid()}", "--workdir", str(CONTAINER_OUTPUT),
               "--env", "HOME=/tmp", "--env", "PYTHONUNBUFFERED=1"]
    for source, target, mode in ((Path(__file__).resolve(), CONTAINER_SCRIPT, ",readonly"),
                                 (tiles_root, CONTAINER_TILES, ",readonly"),
                                 (checkpoint, CONTAINER_CHECKPOINT, ",readonly"),
                                 (output_root, CONTAINER_OUTPUT, "")):
        if any(char in str(source) for char in ',"\r\n'):
            raise ValueError(f"Unsupported character in Docker mount path: {source}")
        command.extend(("--mount", f"type=bind,source={source},target={target}{mode}"))
    command.extend(("--entrypoint", "python", image_id, "-B", CONTAINER_SCRIPT,
                    "--tiles-root", str(CONTAINER_TILES), "--output-root", str(CONTAINER_OUTPUT),
                    "--batch-size", str(args.batch_size), "--precision", args.precision,
                    "--worker-metadata", json.dumps(metadata)))
    if args.patient:
        command.extend(("--patient", args.patient))
    if args.checkpoint_sha256:
        command.extend(("--checkpoint-sha256", args.checkpoint_sha256))
    return command


def run_container(args, tiles_root, output_root):
    checkpoint = args.checkpoint.expanduser().resolve()
    if not checkpoint.is_file():
        raise ValueError(f"UNI v1 checkpoint not found: {checkpoint}. Download pytorch_model.bin from "
                         "https://huggingface.co/MahmoodLab/UNI into models/uni/ or pass --checkpoint.")
    image_id = local_image_id(args.image)
    metadata = {"tiles_root": str(tiles_root), "export_index": str(tiles_root / "export_index.json"),
                "checkpoint_path": str(checkpoint), "image_id": image_id, "host_gpu": args.gpu}
    command = docker_command(args, tiles_root, output_root, checkpoint, image_id, metadata)
    output_root.mkdir(parents=True)
    result = subprocess.run(command)
    index = output_root / "feature_index.json"
    if result.returncode or not index.is_file():
        raise RuntimeError(f"UNI extraction did not finish (container exit {result.returncode}); "
                           f"inspect {output_root} and use a fresh output directory to retry")
    print(f"Feature index: {index}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tiles-root", type=Path, required=True, help="Completed 20x tile export directory")
    parser.add_argument("--output-root", type=Path, required=True, help="New directory for UNI features")
    parser.add_argument("--patient", help="Only include this patient ID from the export index")
    parser.add_argument("--plan-only", action="store_true", help="Validate and list inputs without loading a model")
    parser.add_argument("--checkpoint", type=Path, default=DEFAULT_CHECKPOINT,
                        help="UNI v1 weights (default: models/uni/pytorch_model.bin)")
    parser.add_argument("--checkpoint-sha256", help="Optional expected hash for the UNI checkpoint")
    parser.add_argument("--image", default=DEFAULT_IMAGE, help="Local Docker image with the UNI runtime (never pulled)")
    parser.add_argument("--gpu", type=int, default=0, help="Host GPU index")
    parser.add_argument("--batch-size", type=int, default=16, help="Tiles per UNI inference batch")
    parser.add_argument("--precision", choices=("half", "full"), default="half",
                        help="UNI preprocessing, model, and feature precision")
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--direct", action="store_true", help="Use the current Python and one visible CUDA GPU")
    mode.add_argument("--worker-metadata", type=json.loads, help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if args.gpu < 0 or args.batch_size < 1:
        parser.error("--gpu must be non-negative and --batch-size must be positive")
    if args.checkpoint_sha256 and not re.fullmatch(r"[0-9a-f]{64}", args.checkpoint_sha256):
        parser.error("--checkpoint-sha256 must be a lowercase SHA-256 hex digest")
    try:
        if args.worker_metadata is not None:
            run_worker(args, args.worker_metadata)
            return
        tiles_root, output_root, groups = prepare_run(args.tiles_root, args.output_root, args.patient)
        if args.plan_only:
            describe_groups(groups)
            print("Preview only: no features written.", flush=True)
        elif args.direct:
            run_direct(args, tiles_root, output_root, groups)
        else:
            run_container(args, tiles_root, output_root)
    except (ImportError, OSError, RuntimeError, ValueError) as error:
        parser.exit(1, f"UNI feature extraction error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    os.umask(0o077)
    main()