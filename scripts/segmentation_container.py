"""Run standard tumour segmentation inside the pinned GPU image."""

import argparse
import json
import os
from pathlib import Path
import tempfile

import yaml

from run_segmentation import (
    CONFIG, CONTAINER_PATH, CONTAINER_PYTHON, SEGMENTATION_SCRIPT, collect_scans, geometry_size,
    require_fresh_case, run, setup_model, verify_model, verify_png_outputs,
)

WORKDIR = Path("/workdir")
MODEL_DIR = Path("/models")
OUTPUT_DIR = Path("/output")
CACHE_DIR = Path("/cache")


def segment_scans(inputs, model, checksum, revision, image_id):
    verify_model(model, checksum)
    scans = collect_scans(inputs)
    cases = [OUTPUT_DIR / scan.stem.replace(".", "-") for scan in scans]
    for case in cases:
        require_fresh_case(case)
    env = dict(os.environ, PATH=CONTAINER_PATH)
    for scan, case in zip(scans, cases):
        require_fresh_case(case)
        print(f"Segmenting {scan.name}", flush=True)
        with tempfile.TemporaryDirectory(dir=CACHE_DIR) as scratch:
            run(CONTAINER_PYTHON, str(WORKDIR / SEGMENTATION_SCRIPT), str(scan), str(OUTPUT_DIR),
                scratch, str(model), "--gpu", "0", "--verbose", cwd=WORKDIR, env=env)
        verify_png_outputs(case, geometry_size(case))
        metadata = {"scan": scan.name, "segmentation_commit": revision,
                    "docker_image_id": image_id, "model_md5": checksum}
        (case / "run_metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
        print(f"Mask: {case / 'result_segmentation.png'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--setup-model", action="store_true")
    mode.add_argument("--input", nargs="+")
    parser.add_argument("--revision")
    parser.add_argument("--image-id")
    args = parser.parse_args()
    if args.input and not (args.revision and args.image_id):
        parser.error("--input requires --revision and --image-id")

    model_config = yaml.safe_load(CONFIG.read_text())["model"]
    model = MODEL_DIR / Path(model_config["path"]).name
    if args.setup_model:
        setup_model(model, model_config["url"], model_config["md5"])
        print(f"Verified checkpoint: {model}", flush=True)
    else:
        segment_scans(args.input, model, model_config["md5"], args.revision, args.image_id)


if __name__ == "__main__":
    main()