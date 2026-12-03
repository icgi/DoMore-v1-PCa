"""Plan and optionally extract 10x and 40x tiles from completed segmentation runs."""

import argparse
import json
from pathlib import Path

import yaml

if __package__:
    from . import tiling_core
else:
    import tiling_core

CONFIG = Path(__file__).resolve().parents[1] / "configs/tiling.yaml"
DEFAULT_RESOLUTION = "LOWRES"


def scan_name_for_case(case_dir):
    return json.loads((case_dir / "run_metadata.json").read_text())["scan"]


def plan_case(case_dir, cfg, resolution=DEFAULT_RESOLUTION):
    scan_name = scan_name_for_case(case_dir)
    stem = Path(scan_name).stem.replace(".", "-")
    grid = json.loads((case_dir / "downsampled_scan" / f"{stem}.json").read_text())
    mask_path = case_dir / "result_segmentation.png"
    mask = tiling_core.read_mask(mask_path)
    if mask is None or mask.shape != (grid["target_height"], grid["target_width"]):
        raise ValueError(f"Mask dimensions do not match the downsampled slide: {mask_path}")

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
        "annotation_filename": mask_path.name,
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