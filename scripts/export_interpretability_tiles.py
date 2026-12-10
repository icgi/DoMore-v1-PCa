"""Export 20x RGB tiles with the footprints of existing 10x and 40x tiles."""

import argparse
import csv
import json
from pathlib import Path

import openslide

if __package__:
    from .run_domore_prognosis_batch import load_patients
    from .tiling_core import extract_tiles
else:
    from run_domore_prognosis_batch import load_patients
    from tiling_core import extract_tiles


SOURCE_PIXELS = 512
GRIDS = {"LOWRES": (0.9592, 1024), "HIGHRES": (0.2398, 256)}


def validate_plan(path, tile_dir, slide_name, resolution, dimensions):
    with path.open(encoding="utf-8") as stream:
        plan = json.load(stream)
    if not isinstance(plan, dict) or plan.get("image_filename") != slide_name:
        raise ValueError(f"Plan must identify slide {slide_name}: {path}")
    source_mpp, _ = GRIDS[resolution]
    sizes = plan.get("tile_sizes")
    if (plan.get("desired_size") != SOURCE_PIXELS or plan.get("target_mpp") != source_mpp or
            not isinstance(sizes, dict) or set(sizes) != {resolution}):
        raise ValueError(f"Expected a {SOURCE_PIXELS}-pixel {resolution} plan at {source_mpp} MPP: {path}")
    size = sizes[resolution]
    if type(size) is not int or size <= 0 or size % 2:
        raise ValueError(f"Expected a positive even level-0 crop size: {path}")

    bounds = plan.get("bounds")
    fields = ("x", "y", "width", "height")
    if not isinstance(bounds, dict) or any(type(bounds.get(field)) is not int for field in fields):
        raise ValueError(f"Invalid level-0 bounds: {path}")
    left, top, width, height = (bounds[field] for field in fields)
    slide_width, slide_height = dimensions
    if (left < 0 or top < 0 or width <= 0 or height <= 0 or
            left + width > slide_width or top + height > slide_height):
        raise ValueError(f"Plan bounds do not fit the slide: {path}")

    locations = plan.get("locations")
    if not isinstance(locations, list):
        raise ValueError(f"Expected a list of tile centers: {path}")
    centers, names = set(), set()
    edge_crops = 0
    for index, center in enumerate(locations):
        if (not isinstance(center, list) or len(center) != 2 or
                any(type(coordinate) is not int for coordinate in center) or tuple(center) in centers):
            raise ValueError(f"Invalid or repeated tile center at index {index}: {path}")
        col, row = center
        centers.add((col, row))
        names.add(f"tile_{index:06d}_x{col}_y{row}.png")
        crop_left, crop_top = left + col - size // 2, top + row - size // 2
        crop_right, crop_bottom = crop_left + size, crop_top + size
        if crop_right <= 0 or crop_bottom <= 0 or crop_left >= slide_width or crop_top >= slide_height:
            raise ValueError(f"Tile {index} does not intersect the slide: {path}")
        if crop_left < 0 or crop_top < 0 or crop_right > slide_width or crop_bottom > slide_height:
            edge_crops += 1

    if tile_dir.exists():
        actual = {tile.name for tile in tile_dir.glob("*.png") if tile.is_file()}
        if actual != names:
            raise ValueError(f"Source tile filenames do not match {path}: {len(names - actual)} missing, "
                             f"{len(actual - names)} unexpected in {tile_dir}")
    return plan, edge_crops


def prepare_exports(input_list, pipeline_root, patient):
    patients = load_patients(input_list)
    if patient is not None:
        if patient not in patients:
            raise ValueError(f"Patient not listed in {input_list}: {patient}")
        patients = {patient: patients[patient]}

    jobs = []
    for patient_id, paths in patients.items():
        slides = [Path(path).resolve() for path in paths]
        cases = [slide.stem.replace(".", "-") for slide in slides]
        tiling = pipeline_root / patient_id / "tiling"
        if len(set(cases)) != len(cases):
            raise ValueError(f"Slides must have distinct case names for patient {patient_id}.")
        for slide_path, case in zip(slides, cases):
            plan_paths = {
                resolution: tiling / (f"{case}.json" if resolution == "LOWRES" else f"{case}_{resolution}.json")
                for resolution in GRIDS
            }
            for resolution, plan_path in plan_paths.items():
                if not plan_path.is_file():
                    raise ValueError(f"Missing {resolution} tiling plan: {plan_path}. "
                                     "Check that --input-list matches --pipeline-root and tiling has completed.")
            with openslide.OpenSlide(str(slide_path)) as slide:
                dimensions = slide.dimensions
            source_bounds = None
            for resolution, (source_mpp, output_size) in GRIDS.items():
                plan_path = plan_paths[resolution]
                plan, edge_crops = validate_plan(plan_path, tiling / case / resolution,
                                                 slide_path.name, resolution, dimensions)
                if source_bounds is not None and plan["bounds"] != source_bounds:
                    raise ValueError(f"Source grid bounds disagree for slide {slide_path.name}: {plan_path}")
                source_bounds = plan["bounds"]
                tile_count = len(plan["locations"])
                if not tile_count:
                    print(f"Skipping {patient_id}/{case} {resolution}: no tile centers", flush=True)
                    continue
                info = {
                    "patient_id": patient_id,
                    "case": case,
                    "source_plan": str(plan_path),
                    "source_resolution": resolution,
                    "source_mpp": source_mpp,
                    "native_crop_pixels": plan["tile_sizes"][resolution],
                    "output_pixels": output_size,
                    "nominal_output_mpp": source_mpp * SOURCE_PIXELS / output_size,
                    "output_dir": (Path(patient_id) / case / f"from_{resolution}").as_posix(),
                    "tile_count": tile_count,
                    "slide_edge_crops": edge_crops,
                }
                jobs.append((slide_path, {**plan, "desired_size": output_size}, info))
    return jobs


def run_export(args):
    pipeline_root = args.pipeline_root.expanduser().resolve()
    if not pipeline_root.is_dir():
        raise ValueError(f"Pipeline root does not exist: {pipeline_root}")
    output = args.output_root.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Use a new interpretability output directory: {output}")
    output = output.resolve()
    if pipeline_root in output.parents:
        raise ValueError(f"Interpretability output must be outside the source pipeline root: {output}")

    jobs = prepare_exports(args.input_list.expanduser(), pipeline_root, args.patient)
    if not jobs:
        print("No tiles to export for the selected slides.", flush=True)
    if not args.plan_only:
        output.mkdir(parents=True)
    for slide_path, plan, info in jobs:
        print(f"{info['output_dir']}: {info['tile_count']} tiles at {info['output_pixels']}x{info['output_pixels']} "
              f"({info['slide_edge_crops']} slide-edge crops)", flush=True)
        if not args.plan_only:
            extract_tiles(slide_path, plan, output / info["output_dir"])
    if not args.plan_only:
        index = output / "export_index.json"
        with index.open("x", encoding="utf-8") as stream:
            json.dump([info for _, _, info in jobs], stream, indent=2)
            stream.write("\n")
        print(f"Export index: {index}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-list", type=Path, required=True, help="CSV with patient_id and scan_location")
    parser.add_argument("--pipeline-root", type=Path, required=True, help="Batch root with the original tile plans")
    parser.add_argument("--output-root", type=Path, required=True, help="New directory for the 20x export")
    parser.add_argument("--patient", help="Only export this patient ID from the CSV")
    parser.add_argument("--plan-only", action="store_true", help="Validate source plans and print counts without writing")
    args = parser.parse_args()
    try:
        run_export(args)
    except (OSError, ValueError, csv.Error, openslide.OpenSlideError) as error:
        parser.exit(1, f"Interpretability export error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    main()