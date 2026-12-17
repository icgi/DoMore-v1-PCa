"""Run tile export, UNI extraction, clustering, and the histotyping join."""

import argparse
import csv
from datetime import datetime, timezone
import json
import os
from pathlib import Path, PurePosixPath
import subprocess
import sys

if __package__:
    from .assign_tile_clusters import (DEFAULT_CLUSTER_COUNT, add_fit_tile_cap_arguments, count_fit_tiles,
                                       fit_tile_caps_from_args)
else:
    from assign_tile_clusters import (DEFAULT_CLUSTER_COUNT, add_fit_tile_cap_arguments, count_fit_tiles,
                                      fit_tile_caps_from_args)


ROOT = Path(__file__).resolve().parents[1]


def slide_mount_roots(input_list):
    with Path(input_list).open(encoding="utf-8-sig", newline="") as source:
        rows = csv.DictReader(source, strict=True)
        if (rows.fieldnames or []).count("scan_location") != 1:
            raise ValueError("expected exactly one scan_location column")
        roots = set()
        for row in rows:
            location = row["scan_location"] or ""
            slide = PurePosixPath("/" + location.lstrip("/"))
            if (not location.startswith("/") or not slide.name or ".." in slide.parts or
                    any(char in location for char in "\r\n\0")):
                raise ValueError(f"line {rows.line_num}: scan_location must be an absolute slide path "
                                 "without '..' or line breaks")
            roots.add(str(slide.parent))
    if not roots:
        raise ValueError("no slides listed")
    return sorted(roots)


def stage_command(python, script, *args):
    return [python, "-B", f"scripts/{script}.py", *map(str, args)]


def run_pipeline(args, container, tile_caps):
    if container:
        tiling_python = cluster_python = sys.executable
        run_parent = Path("/output")
    else:
        tiling_python = os.environ.get("DOMORE_TILING_PYTHON") or str(Path.home() / ".venvs/domore-tiling/bin/python")
        cluster_python = os.environ.get("DOMORE_CLUSTERING_PYTHON") or str(Path.home() / ".venvs/domore-clustering/bin/python")
        run_parent = Path("results/interpretability")

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    output = args.output_root or run_parent / f"run_{stamp}_{os.getpid()}"
    if output.exists() or output.is_symlink():
        raise ValueError(f"Run directory already exists: {output}. Choose a fresh --output-root.")
    tiles, features, clusters, histotyping = (output / name for name in ("tiles", "features", "clusters", "histotyping"))
    patient_args = ["--patient", args.patient] if args.patient else []
    export = stage_command(tiling_python, "export_interpretability_tiles", "--input-list", args.input_list,
                           "--pipeline-root", args.pipeline_root, "--output-root", tiles, *patient_args)
    print(f"20x tiles: {tiles}\nUNI features: {features}\nTile clusters: {clusters}\nTile histotyping: {histotyping}",
          flush=True)
    if args.plan_only:
        os.execvp(export[0], [*export, "--plan-only"])

    print("Exporting 20x tiles...", flush=True)
    subprocess.run(export, check=True)
    try:
        groups = json.loads((tiles / "export_index.json").read_text(encoding="utf-8"))
        if not isinstance(groups, list):
            raise ValueError("Expected a list of tile groups")
        count_fit_tiles(groups, args.n_clusters, tile_caps=tile_caps)
    except (OSError, ValueError) as error:
        raise ValueError(f"Cannot cluster this tile export: {error}") from error
    if not groups:
        print("No tiles exported; skipping UNI features, clustering, and histotyping.", flush=True)
        return

    probe = subprocess.run([cluster_python, "-B", "-c", "import h5py; from sklearn.cluster import KMeans"])
    if probe.returncode:
        if container:
            raise RuntimeError("Clustering dependencies unavailable. Rebuild the interpretability image.")
        raise RuntimeError("Install the clustering dependencies in Python 3.11 and set DOMORE_CLUSTERING_PYTHON.")

    uni = stage_command(sys.executable, "extract_uni_features", "--tiles-root", tiles, "--output-root", features,
                        "--batch-size", args.batch_size, "--precision", args.precision, *patient_args)
    if container:
        uni.append("--direct")
    else:
        uni.extend(("--gpu", str(args.gpu if args.gpu is not None else 0)))
        image = args.image or os.environ.get("DOMORE_UNI_IMAGE")
        if image:
            uni.extend(("--image", image))
    if args.checkpoint:
        uni.extend(("--checkpoint", args.checkpoint))
    if args.checkpoint_sha256:
        uni.extend(("--checkpoint-sha256", args.checkpoint_sha256))

    print("Extracting UNI features...", flush=True)
    subprocess.run(uni, check=True)
    print("Fitting tile clusters on CPU...", flush=True)
    subprocess.run(stage_command(cluster_python, "assign_tile_clusters", "--features-root", features,
                                 "--output-root", clusters, "--n-clusters", args.n_clusters,
                                 "--lowres-tiles-per-patient", tile_caps["LOWRES"],
                                 "--highres-tiles-per-patient", tile_caps["HIGHRES"], *patient_args), check=True)
    print("Joining tile histotyping scores...", flush=True)
    join = stage_command(sys.executable, "join_tile_histotyping", "--clusters-csv", clusters / "tile_clusters.csv",
                         "--pipeline-root", args.pipeline_root, "--output-root", histotyping)
    os.execvp(join[0], join)


def main(argv=None):
    container = os.environ.get("DOMORE_INTERPRETABILITY_RUNTIME") == "container"
    parser = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    parser.add_argument("--input-list", default="/input/input_list.csv" if container else "examples/input_list.csv",
                        help="CSV used for the prognosis batch")
    parser.add_argument("--pipeline-root", default="/input/prognosis" if container else "results/pipeline/batch",
                        help="Batch directory with the saved tiling plans")
    parser.add_argument("--output-root", type=Path, help="Fresh run directory")
    parser.add_argument("--patient", help="Run all stages for only this patient")
    parser.add_argument("--plan-only", action="store_true", help="Preview tile export without writing")
    parser.add_argument("--gpu", type=int, help="Host GPU index (legacy launcher only)")
    parser.add_argument("--image", help="UNI runtime image (legacy launcher only)")
    parser.add_argument("--batch-size", type=int, default=16, help="Tiles per UNI batch")
    parser.add_argument("--n-clusters", type=int, default=DEFAULT_CLUSTER_COUNT, help="K-means clusters per grid")
    add_fit_tile_cap_arguments(parser)
    parser.add_argument("--precision", choices=("half", "full"), default="half", help="UNI precision")
    parser.add_argument("--checkpoint", default=os.environ.get("DOMORE_UNI_CHECKPOINT") or
                        ("/model/pytorch_model.bin" if container else None), help="Path to UNI v1 weights")
    parser.add_argument("--checkpoint-sha256", default=os.environ.get("DOMORE_UNI_CHECKPOINT_SHA256"),
                        help="Expected SHA-256 digest of the UNI checkpoint")
    parser.add_argument("--list-slide-roots", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args(argv)
    if container and (args.gpu is not None or args.image is not None):
        parser.error("--gpu and --image are legacy launcher options; select the GPU and image in docker run")
    if args.n_clusters < 1:
        parser.error("--n-clusters must be a positive integer")
    tile_caps = fit_tile_caps_from_args(parser, args)

    os.chdir(ROOT)
    os.umask(0o077)
    try:
        if args.list_slide_roots:
            print(*slide_mount_roots(args.input_list), sep="\n")
        else:
            run_pipeline(args, container, tile_caps)
    except subprocess.CalledProcessError as error:
        return error.returncode if error.returncode > 0 else 128 - error.returncode
    except (OSError, RuntimeError, ValueError, csv.Error) as error:
        parser.exit(1, f"Interpretability pipeline error: {error}\n")
    except KeyboardInterrupt:
        return 130
    return 0


if __name__ == "__main__":
    sys.exit(main())