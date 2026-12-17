"""Fit k-means clusters per source resolution on extracted UNI tile embeddings."""

import argparse
import csv
from importlib.metadata import version
import json
import os
from pathlib import Path
import re

if __package__:
    from .extract_uni_features import EXPORTED_PIXELS, FEATURES, UNI_ARCHITECTURE, sha256_file
else:
    from extract_uni_features import EXPORTED_PIXELS, FEATURES, UNI_ARCHITECTURE, sha256_file


DEFAULT_CLUSTER_COUNT = 100
FIT_TILE_CAPS = {"LOWRES": 100, "HIGHRES": 1000}
FIT_SAMPLE_SEED = 0
CSV_FIELDS = ("patient_id", "case", "source_resolution", "tile_name", "tile_id",
              "col", "row", "tile_path", "cluster", "distance")


def add_fit_tile_cap_arguments(parser):
    for grid, default in FIT_TILE_CAPS.items():
        parser.add_argument(f"--{grid.lower()}-tiles-per-patient", type=int, default=default,
                            help=f"Max {grid} training tiles per patient (default: %(default)s)")


def fit_tile_caps_from_args(parser, args):
    tile_caps = {grid: getattr(args, f"{grid.lower()}_tiles_per_patient") for grid in FIT_TILE_CAPS}
    for grid, count in tile_caps.items():
        if count < 1:
            parser.error(f"--{grid.lower()}-tiles-per-patient must be a positive integer")
    return tile_caps


def count_fit_tiles(entries, n_clusters=DEFAULT_CLUSTER_COUNT, *, tile_caps=FIT_TILE_CAPS):
    counts = {}
    patient_counts = {}
    for entry in entries:
        if not isinstance(entry, dict):
            raise ValueError("Expected a tile group in the completed index")
        patient = entry.get("patient_id")
        if not isinstance(patient, str) or not patient:
            raise ValueError("Invalid patient ID in the completed index")
        grid, count = entry.get("source_resolution"), entry.get("tile_count")
        if not isinstance(grid, str) or grid not in EXPORTED_PIXELS or type(count) is not int or count < 1:
            raise ValueError("Invalid source resolution or tile count in the completed index")
        counts[grid] = counts.get(grid, 0) + count
        key = (grid, patient)
        patient_counts[key] = patient_counts.get(key, 0) + count
    fit_counts = dict.fromkeys(counts, 0)
    for (grid, _), count in patient_counts.items():
        fit_counts[grid] += min(count, tile_caps[grid])
    for grid, count in fit_counts.items():
        if count < n_clusters:
            raise ValueError(f"{grid}: need at least {n_clusters} training tiles for k-means; "
                             f"per-patient caps allow {count} of {counts[grid]} tiles")
    return counts, fit_counts


def load_feature_groups(features_root, patient=None):
    index_path = features_root / "feature_index.json"
    if not index_path.is_file() or index_path.is_symlink():
        raise ValueError(f"Missing a completed UNI feature index: {index_path}")
    index = json.loads(index_path.read_text(encoding="utf-8"))
    if (not isinstance(index, dict) or index.get("extractor") != "uni" or
            index.get("feature_dim") != FEATURES or
            index.get("architecture", UNI_ARCHITECTURE) != UNI_ARCHITECTURE or
            not isinstance(index.get("groups"), list) or not index["groups"]):
        raise ValueError(f"Expected a completed {FEATURES}-dimensional UNI v1 export: {index_path}")

    seen, groups = set(), []
    for entry in index["groups"]:
        if not isinstance(entry, dict):
            raise ValueError(f"Invalid feature group in {index_path}")
        patient_id, case, grid = (entry.get(key) for key in ("patient_id", "case", "source_resolution"))
        if (not isinstance(patient_id, str) or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", patient_id) or
                not isinstance(case, str) or case in ("", ".", "..") or Path(case).name != case or
            not isinstance(grid, str) or grid not in EXPORTED_PIXELS):
            raise ValueError(f"Invalid patient, case, or resolution in {index_path}")
        tile_dir = Path(patient_id) / case / f"from_{grid}"
        relative_path = tile_dir.with_suffix(".h5")
        count = entry.get("tile_count")
        if (relative_path in seen or entry.get("feature_file") != relative_path.as_posix() or
                entry.get("output_dir") != tile_dir.as_posix() or type(count) is not int or count < 1):
            raise ValueError(f"Invalid, duplicate, or noncanonical feature group: {relative_path}")
        seen.add(relative_path)
        if patient is None or patient == patient_id:
            path = features_root / relative_path
            if not path.is_file() or path.resolve() != path:
                raise ValueError(f"Expected the original UNI feature file: {path}")
            groups.append((entry, path))
    if not groups:
        raise ValueError(f"No UNI features for patient {patient} in {index_path}")
    return index, groups


def validate_feature_file(source, entry):
    import h5py

    if source.attrs.get("extractor") != "uni" or source.attrs.get("source_resolution") != entry["source_resolution"]:
        raise ValueError(f"HDF5 provenance does not match the UNI feature index: {source.filename}")
    count = entry["tile_count"]
    for name, shape in {"features": (count, FEATURES), "tile_names": (count,),
                        "tile_ids": (count,), "coords": (count, 2)}.items():
        dataset = source.get(name)
        if not isinstance(dataset, h5py.Dataset) or dataset.shape != shape:
            raise ValueError(f"Expected {name} with shape {shape} in {source.filename}")
    if (source["features"].dtype.kind != "f" or source["tile_ids"].dtype.kind not in "iu" or
            source["coords"].dtype.kind not in "iu" or h5py.check_string_dtype(source["tile_names"].dtype) is None):
        raise ValueError(f"Unexpected UNI dataset types in {source.filename}")


def sample_fit_rows(grid, groups, *, tile_caps=FIT_TILE_CAPS):
    import numpy as np

    by_patient = {}
    for entry, path in groups:
        if entry["source_resolution"] == grid:
            by_patient.setdefault(entry["patient_id"], []).append((entry, path))

    rng = np.random.default_rng(FIT_SAMPLE_SEED)
    cap = tile_caps[grid]
    sampled = {}
    for patient_groups in by_patient.values():
        count = sum(entry["tile_count"] for entry, _ in patient_groups)
        if count <= cap:
            continue
        rows = np.sort(rng.choice(count, size=cap, replace=False))
        offset = first = 0
        for entry, path in patient_groups:
            stop = offset + entry["tile_count"]
            last = rows.searchsorted(stop)
            sampled[path] = rows[first:last] - offset
            offset, first = stop, last
    return sampled


def fit_grid(grid, groups, fit_count, batch_size, n_clusters, *, tile_caps=FIT_TILE_CAPS):
    import h5py
    import numpy as np
    from sklearn.cluster import KMeans

    sampled = sample_fit_rows(grid, groups, tile_caps=tile_caps)
    vectors = np.empty((fit_count, FEATURES), dtype=np.float64)
    offset = 0
    for entry, path in groups:
        if entry["source_resolution"] != grid:
            continue
        rows = sampled.get(path)
        count = entry["tile_count"] if rows is None else len(rows)
        if not count:
            continue
        with h5py.File(path, "r") as source:
            features = source["features"]
            for start in range(0, count, batch_size):
                stop = min(start + batch_size, count)
                batch = vectors[offset + start:offset + stop]
                selection = slice(start, stop) if rows is None else rows[start:stop]
                features.read_direct(batch, source_sel=selection)
                if not np.isfinite(batch).all():
                    raise ValueError(f"Expected finite UNI vectors in training rows from {path}")
        offset += count

    model = KMeans(n_clusters=n_clusters, n_init=10, random_state=0).fit(vectors)
    if not np.isfinite(model.cluster_centers_).all():
        raise ValueError(f"{grid}: k-means produced nonfinite centers")
    if np.unique(model.labels_).size != n_clusters:
        raise ValueError(f"{grid}: k-means did not populate all {n_clusters} clusters")
    return model


def write_centers(path, centers):
    with path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("cluster", *range(FEATURES)))
        writer.writerows((label, *center) for label, center in enumerate(centers))


def write_assignments(writer, source, entry, model, batch_size):
    import numpy as np

    names = source["tile_names"].asstr()
    count = entry["tile_count"]
    labels = set()
    for start in range(0, count, batch_size):
        batch = slice(start, min(start + batch_size, count))
        vectors = np.asarray(source["features"][batch], dtype=np.float64)
        if not np.isfinite(vectors).all():
            raise ValueError(f"Expected finite UNI vectors in {source.filename}, rows {batch.start}:{batch.stop}")
        assigned = model.predict(vectors)
        distances = np.linalg.norm(vectors - model.cluster_centers_[assigned], axis=1)
        if not np.isfinite(distances).all():
            raise ValueError(f"Nonfinite distance to a fitted center in {source.filename}")
        rows = zip(names[batch], source["tile_ids"][batch], source["coords"][batch], assigned, distances)
        for expected_id, (name, tile_id, coords, label, distance) in enumerate(rows, start):
            col, row = map(int, coords)
            if tile_id != expected_id or name != f"tile_{expected_id:06d}_x{col}_y{row}.png":
                raise ValueError(f"Tile metadata is not aligned at row {expected_id} in {source.filename}")
            cluster = int(label)
            labels.add(cluster)
            writer.writerow((entry["patient_id"], entry["case"], entry["source_resolution"],
                             name, expected_id, col, row, f"{entry['output_dir']}/{name}",
                             cluster, float(distance)))
    return labels


def run_assignment(args, *, tile_caps=FIT_TILE_CAPS):
    import h5py

    features_root = args.features_root.expanduser().resolve()
    output = args.output_root.expanduser()
    if output.exists() or output.is_symlink():
        raise ValueError(f"Use a new cluster assignment output directory: {output}")
    output = output.resolve()
    if features_root in output.parents:
        raise ValueError(f"Cluster output must be outside the UNI feature directory: {output}")
    index, groups = load_feature_groups(features_root, args.patient)
    n_clusters = args.n_clusters
    tile_counts, fit_counts = count_fit_tiles((entry for entry, _ in groups), n_clusters, tile_caps=tile_caps)
    for entry, path in groups:
        with h5py.File(path, "r") as source:
            validate_feature_file(source, entry)

    for grid, fit_count in fit_counts.items():
        fit_mib = 2 * fit_count * FEATURES * 8 / 2**20
        print(f"{grid}: {fit_count} of {tile_counts[grid]} UNI tiles for {n_clusters} clusters; "
              f"fit matrices ~{fit_mib:.1f} MiB plus workspace", flush=True)
    if args.plan_only:
        print("Preview only: no clustering run or results written.", flush=True)
        return

    models = {}
    for grid, fit_count in fit_counts.items():
        print(f"Fitting {grid} k-means...", flush=True)
        models[grid] = fit_grid(grid, groups, fit_count, args.batch_size, n_clusters, tile_caps=tile_caps)

    output.mkdir(parents=True)
    table = output / "tile_clusters.csv"
    table_partial = output / "tile_clusters.csv.partial"
    observed_labels = {grid: set() for grid in models}
    with table_partial.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(CSV_FIELDS)
        for entry, path in groups:
            grid = entry["source_resolution"]
            with h5py.File(path, "r") as source:
                observed_labels[grid].update(write_assignments(writer, source, entry, models[grid], args.batch_size))

    staged = [(table_partial, table)]
    center_metadata = {}
    for grid, model in models.items():
        if len(observed_labels[grid]) != n_clusters:
            raise ValueError(f"{grid}: predictions did not populate all {n_clusters} clusters")
        path = output / f"tile-cluster-centers_uni_kmeans-{grid.lower()}.csv"
        partial = path.with_suffix(".csv.partial")
        write_centers(partial, model.cluster_centers_)
        staged.append((partial, path))
        center_metadata[grid] = {"path": str(path), "sha256": sha256_file(partial),
                                 "cluster_count": n_clusters, "tile_count": tile_counts[grid],
                                 "fit_tile_count": fit_counts[grid]}

    source_index = features_root / "feature_index.json"
    manifest = {
        "method": "k-means fitted per source resolution",
        "metric": "euclidean",
        "feature_transform": None,
        "feature_dtype": "float64",
        "kmeans_params": next(iter(models.values())).get_params(),
        "fit_sampling": {"method": "uniform without replacement per patient and source resolution",
                 "seed": FIT_SAMPLE_SEED, "max_tiles_per_patient": tile_caps},
        "source_feature_index": str(source_index),
        "source_feature_index_sha256": sha256_file(source_index),
        "assigner_sha256": sha256_file(Path(__file__)),
        "tiles_root": index.get("tiles_root"),
        "patient": args.patient,
        "center_sets": center_metadata,
        "packages": {name: version(name) for name in ("numpy", "h5py", "scikit-learn", "scipy", "joblib", "threadpoolctl")},
        "assignments": table.name,
        "tile_count": sum(tile_counts.values()),
    }
    manifest_partial = output / "cluster_index.json.partial"
    with manifest_partial.open("x", encoding="utf-8") as stream:
        json.dump(manifest, stream, indent=2)
        stream.write("\n")
    for partial, path in staged:
        partial.rename(path)
    manifest_partial.rename(output / "cluster_index.json")
    print(f"Cluster assignments: {table}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--features-root", type=Path, required=True, help="Completed UNI feature directory")
    parser.add_argument("--output-root", type=Path, required=True, help="New directory for fitted centers and tile labels")
    parser.add_argument("--patient", help="Fit and label tiles from only this patient ID")
    parser.add_argument("--n-clusters", type=int, default=DEFAULT_CLUSTER_COUNT,
                        help="K-means clusters per source resolution (default: %(default)s)")
    add_fit_tile_cap_arguments(parser)
    parser.add_argument("--batch-size", type=int, default=1024, help="Rows per read or prediction batch, not per fit")
    parser.add_argument("--plan-only", action="store_true", help="Check feature files and fit size without clustering")
    args = parser.parse_args(argv)
    if args.n_clusters < 1:
        parser.error("--n-clusters must be positive")
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    tile_caps = fit_tile_caps_from_args(parser, args)
    try:
        run_assignment(args, tile_caps=tile_caps)
    except ImportError as error:
        parser.exit(1, f"Install the clustering dependencies from requirements-clustering.txt: {error}\n")
    except MemoryError:
        parser.exit(1, "Not enough memory to fit k-means on the sampled tiles. Use --plan-only to estimate fit size.\n")
    except (OSError, ValueError, OverflowError, csv.Error) as error:
        parser.exit(1, f"Tile cluster assignment error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    os.umask(0o077)
    for variable, override, default in (
        ("OPENBLAS_NUM_THREADS", "DOMORE_CLUSTERING_BLAS_THREADS", "1"),
        ("OMP_NUM_THREADS", "DOMORE_CLUSTERING_OMP_THREADS", "8"),
    ):
        value = os.environ.get(override, default)
        if not re.fullmatch(r"[1-9][0-9]*", value):
            raise SystemExit(f"{override} must be a positive integer")
        os.environ[variable] = value
    main()