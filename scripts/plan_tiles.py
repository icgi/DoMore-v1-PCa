"""Plan and optionally extract 10x and 40x tiles from completed segmentation runs."""

import argparse
import json
from pathlib import Path

import cv2
import yaml

if __package__:
    from . import tiling_core
else:
    import tiling_core

CONFIG = Path(__file__).resolve().parents[1] / "configs/tiling.yaml"
DEFAULT_RESOLUTION = "LOWRES"
MASK_FILENAME = "result_segmentation.png"


def segmentation_detail(case_dir, name):
    original = case_dir / name
    archived = case_dir.parent / ".artifacts" / case_dir.name / name
    return archived if not original.exists() and archived.exists() else original


def scan_name_for_case(case_dir):
    return json.loads(segmentation_detail(case_dir, "run_metadata.json").read_text())["scan"]


def load_segmentation(case_dir):
    scan_name = scan_name_for_case(case_dir)
    stem = Path(scan_name).stem.replace(".", "-")
    reference = segmentation_detail(case_dir, "downsampled_scan") / f"{stem}.png"
    grid = json.loads(reference.with_suffix(".json").read_text())
    mask_path = case_dir / MASK_FILENAME
    mask = tiling_core.read_mask(mask_path)
    if mask is None or mask.shape != (grid["target_height"], grid["target_width"]):
        raise ValueError(f"Mask dimensions do not match the downsampled slide: {mask_path}")
    return scan_name, reference, grid, mask


def write_segmentation_overlay(case_dir):
    _, reference, _, mask = load_segmentation(case_dir)
    image = cv2.imread(str(reference), cv2.IMREAD_COLOR)
    if image is None or image.shape[:2] != mask.shape:
        raise ValueError(f"Downsampled slide is unreadable or does not match the mask dimensions: {reference}")
    contours, _ = cv2.findContours(mask, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    cv2.drawContours(image, contours, -1, (255, 255, 0), thickness=2)
    overlay = case_dir / "segmentation_overlay.png"
    encoded, png = cv2.imencode(".png", image)
    if not encoded:
        raise OSError(f"Cannot encode segmentation overlay: {overlay}")
    with overlay.open("xb") as handle:
        handle.write(png)
    return overlay


def plan_case(case_dir, cfg, resolution=DEFAULT_RESOLUTION):
    scan_name, _, grid, mask = load_segmentation(case_dir)
    desired_size = cfg["desired_size"]
    target_mpp = cfg["resolutions"][resolution]
    tile_size = tiling_core.tile_size_at_mpp(
        grid["lvl0_mpp-x"], grid["lvl0_mpp-y"], desired_size, target_mpp
    )
    if tile_size <= 0:
        raise ValueError(f"Calculated tile size must be positive: {case_dir}")
    downsample = (grid["lvl0_width"] / mask.shape[1] + grid["lvl0_height"] / mask.shape[0]) / 2
    centers = tiling_core.centers_from_mask(mask, downsample, tile_size)
    return {
        "image_filename": scan_name,
        "annotation_filename": MASK_FILENAME,
        "locations": centers,
        "tile_sizes": {resolution: tile_size},
        "desired_size": desired_size,
        "bounds": {
            "x": grid["lvl0_start_col"], "y": grid["lvl0_start_row"],
            "width": grid["lvl0_width"], "height": grid["lvl0_height"],
        },
        "source_revision": cfg["source_revision"],
        "target_mpp": target_mpp,
    }


def main():
    cfg = yaml.safe_load(CONFIG.read_text())
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, nargs="+", required=True,
                        help="One or more completed segmentation case directories")
    parser.add_argument("--slides", type=Path, nargs="+",
                        help="Matching WSI file(s) by basename; omit to only write plans")
    parser.add_argument("--output", type=Path, required=True, help="Directory for plans and tile PNGs")
    parser.add_argument("--resolution", choices=[*cfg["resolutions"], "BOTH"], default=DEFAULT_RESOLUTION,
                        help="Tile resolution: LOWRES (10x, default), HIGHRES (40x), or BOTH")
    parser.add_argument("--segmentation-overlay", action="store_true",
                        help="Save a tumour outline on the segmentation reference image for each slide")
    args = parser.parse_args()
    inputs = [case.expanduser().resolve() for case in args.input]
    output = args.output.expanduser().resolve()
    if len({case.name for case in inputs}) != len(inputs):
        parser.error("Input case directories must have distinct names.")

    slides = {}
    for path in args.slides or []:
        path = path.expanduser().absolute()
        if not path.is_file() or path.name in slides:
            parser.error(f"Slide must exist and have a unique basename: {path}")
        slides[path.name] = path
    if args.slides is not None:
        scan_names = {scan_name_for_case(case) for case in inputs}
        if len(scan_names) != len(inputs) or set(slides) != scan_names:
            parser.error("Provide one slide matching the recorded basename for each input case.")

    resolutions = cfg["resolutions"] if args.resolution == "BOTH" else [args.resolution]
    jobs = []
    for case in inputs:
        for resolution in resolutions:
            suffix = "" if resolution == DEFAULT_RESOLUTION else f"_{resolution}"
            path = output / f"{case.name}{suffix}.json"
            tiles = output / case.name / resolution
            if path.exists() or (slides and tiles.exists()):
                parser.error(f"Output already exists for {case.name} {resolution}: {output}")
            jobs.append((case, resolution, path, tiles))
    if len({path for _, _, path, _ in jobs}) != len(jobs):
        parser.error("Input case names would produce conflicting plan filenames.")

    if args.segmentation_overlay:
        for case in inputs:
            print(f"Segmentation overlay: {write_segmentation_overlay(case)}")

    output.mkdir(parents=True, exist_ok=True)
    for case, resolution, path, tiles in jobs:
        plan = plan_case(case, cfg, resolution)
        if slides:
            tiling_core.extract_tiles(slides[plan["image_filename"]], plan, tiles)
        with path.open("x") as stream:
            json.dump(plan, stream, indent=2)
            stream.write("\n")
        result = "tiles extracted" if slides else "tile locations"
        print(f"{path}: {len(plan['locations'])} {resolution} {result}")


if __name__ == "__main__":
    main()