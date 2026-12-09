"""Join tile cluster assignments to DoMore scores and summarize each cluster."""

import argparse
from collections import defaultdict
from contextlib import contextmanager
import csv
import json
from math import fsum, nan, sqrt
import os
from pathlib import Path, PurePosixPath
import re
from statistics import quantiles, variance

if __package__:
    from .extract_uni_features import EXPORTED_PIXELS, TILE_NAME, sha256_file
    from .run_inference import MODEL_IDS
else:
    from extract_uni_features import EXPORTED_PIXELS, TILE_NAME, sha256_file
    from run_inference import MODEL_IDS


JOIN_FIELDS = ("patient_id", "case", "source_resolution", "tile_name")
MODEL_FIELDS = tuple(f"{model}_1" for model in MODEL_IDS)
SCORE_FIELD = "histotyping_score"
SUMMARY_PERCENTILES = (5, 25, 50, 75, 95)
SUMMARY_FIELDS = ("cluster", "size", "num_patients", "mean", "median", "variance", "stddev",
                  *(f"percentile-{percentile:02d}" for percentile in SUMMARY_PERCENTILES), "min", "max")


@contextmanager
def read_table(path, required):
    with path.open(encoding="utf-8", newline="") as stream:
        reader = csv.DictReader(stream, strict=True)
        try:
            fields = reader.fieldnames or []
            missing = set(required).difference(fields)
            if missing:
                raise ValueError(f"Missing columns in {path}: {', '.join(sorted(missing))}")
            if "" in fields or len(set(fields)) != len(fields):
                raise ValueError(f"Empty or duplicate column names in {path}")

            def rows():
                for row in reader:
                    if None in row or None in row.values():
                        raise ValueError(f"Unexpected number of fields in {path}:{reader.line_num}")
                    yield reader.line_num, row

            yield fields, rows()
        except csv.Error as error:
            raise ValueError(f"Malformed CSV in {path}:{reader.line_num}: {error}") from error


def read_assignments(path):
    assignments = {}
    with read_table(path, (*JOIN_FIELDS, "cluster")) as (fields, rows):
        if SCORE_FIELD in fields:
            raise ValueError(f"Cluster table already contains {SCORE_FIELD}: {path}")
        for line, row in rows:
            patient, case, grid, name = key = tuple(row[field] for field in JOIN_FIELDS)
            if (not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_.-]*", patient) or
                    case in ("", ".", "..") or PurePosixPath(case).name != case or
                    grid not in EXPORTED_PIXELS or not TILE_NAME.fullmatch(name) or
                    not row["cluster"].strip()):
                raise ValueError(f"Invalid assigned tile identity or missing cluster in {path}:{line}")
            if key in assignments:
                raise ValueError(f"Duplicate assigned tile in {path}:{line}: {'/'.join(key)}")
            assignments[key] = row
    if not assignments:
        raise ValueError(f"No tile cluster assignments in {path}")
    return fields, assignments


def tile_score(row, path, line):
    message = f"Expected five finite class-1 probabilities in [0, 1] in {path}:{line}"
    try:
        values = [float(row[field]) for field in MODEL_FIELDS]
    except ValueError as error:
        raise ValueError(message) from error
    if not all(0.0 <= value <= 1.0 for value in values):
        raise ValueError(message)
    return fsum(values) / len(values)


def match_scores(pipeline_root, assignments):
    scores, file_lists = {}, []
    coverage = {grid: {"matched": 0, "missing": 0, "unused": 0} for grid in EXPORTED_PIXELS}
    scopes = set()
    for patient, _, grid, _ in assignments:
        scopes.add((patient, grid))
        coverage[grid]["missing"] += 1

    for patient, grid in sorted(scopes):
        path = pipeline_root / patient / "inference" / grid / "file_lists" / f"{patient}.txt"
        if not path.is_file() or path.resolve() != path:
            raise ValueError(f"Missing or redirected inference file list: {path}")
        file_lists.append(path)
        seen = set()
        counts = coverage[grid]
        with read_table(path, ("filename", *MODEL_FIELDS)) as (_, rows):
            for line, row in rows:
                tile = PurePosixPath(row["filename"])
                case = tile.parent.parent.name
                if (not case or case == ".." or tile.parent.name != grid or
                        not TILE_NAME.fullmatch(tile.name)):
                    raise ValueError(f"Expected a <case>/{grid}/<tile>.png filename in {path}:{line}")
                key = (patient, case, grid, tile.name)
                if key in seen:
                    raise ValueError(f"Duplicate inference tile in {path}:{line}: {'/'.join(key)}")
                seen.add(key)
                if key in assignments:
                    scores[key] = tile_score(row, path, line)
                    counts["matched"] += 1
                    counts["missing"] -= 1
                else:
                    counts["unused"] += 1

    for grid, counts in coverage.items():
        print(f"{grid}: {counts['matched']} matched, {counts['missing']} missing, "
              f"{counts['unused']} unused inference rows", flush=True)
    if len(scores) != len(assignments):
        missing_key = next(key for key in assignments if key not in scores)
        raise ValueError(f"Missing inference score for {'/'.join(missing_key)}. "
                         "Check that --pipeline-root is the batch used to export the tiles.")
    return scores, file_lists, coverage


def summarize_clusters(assignments, scores):
    by_grid = {grid: defaultdict(list) for grid in EXPORTED_PIXELS}
    for key, assignment in assignments.items():
        patient, _, grid, _ = key
        by_grid[grid][assignment["cluster"]].append((patient, scores[key]))

    summaries = {}
    for grid, clusters in by_grid.items():
        rows = []
        for cluster, tiles in clusters.items():
            patients, values = zip(*tiles)
            size = len(values)
            sample_variance = variance(values) if size > 1 else nan
            cutoffs = quantiles(values, n=100, method="inclusive") if size > 1 else None
            percentiles = {f"percentile-{percentile:02d}": cutoffs[percentile - 1] if cutoffs else values[0]
                           for percentile in SUMMARY_PERCENTILES}
            rows.append({"cluster": cluster, "size": size, "num_patients": len(set(patients)),
                         "mean": fsum(values) / size, "median": percentiles["percentile-50"],
                         "variance": sample_variance, "stddev": sqrt(sample_variance),
                         **percentiles, "min": min(values), "max": max(values)})
        if rows:
            summaries[grid] = sorted(rows, key=lambda row: (row["mean"], row["cluster"]))
    return summaries


def run_join(args):
    clusters_csv = args.clusters_csv.expanduser().resolve()
    pipeline_root = args.pipeline_root.expanduser().resolve()
    output = args.output_root.expanduser()
    if not clusters_csv.is_file():
        raise ValueError(f"Missing cluster assignment CSV: {clusters_csv}")
    if not pipeline_root.is_dir():
        raise ValueError(f"Pipeline root does not exist: {pipeline_root}")
    if output.exists() or output.is_symlink():
        raise ValueError(f"Use a new histotyping output directory: {output}")
    output = output.resolve()
    if pipeline_root in output.parents or clusters_csv.parent in output.parents:
        raise ValueError(f"Histotyping output must be outside the input directories: {output}")

    fields, assignments = read_assignments(clusters_csv)
    scores, file_lists, coverage = match_scores(pipeline_root, assignments)
    if args.plan_only:
        print("Preview only: no histotyping table written.", flush=True)
        return

    table = output / "tile_clusters_with_histotyping.csv"
    index = output / "histotyping_index.json"
    summaries = summarize_clusters(assignments, scores)
    summary_paths = {grid: output / f"ht-score_tile-cluster-dist_{grid.lower()}_summary.csv" for grid in summaries}
    metadata = {
        "table": table.name,
        "tile_count": len(assignments),
        "join_fields": JOIN_FIELDS,
        "score": {"column": SCORE_FIELD, "method": "arithmetic mean", "columns": MODEL_FIELDS},
        "cluster_summaries": {"files": {grid: path.name for grid, path in summary_paths.items()},
                              "num_patients": "unique patient_id", "variance_ddof": 1,
                              "percentile_method": "linear"},
        "clusters_csv": str(clusters_csv),
        "clusters_csv_sha256": sha256_file(clusters_csv),
        "pipeline_root": str(pipeline_root),
        "file_lists": [{"path": path.relative_to(pipeline_root).as_posix(), "sha256": sha256_file(path)}
                       for path in file_lists],
        "coverage": coverage,
    }
    output.mkdir(parents=True)
    table_partial = table.with_suffix(".csv.partial")
    index_partial = index.with_suffix(".json.partial")
    with table_partial.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, [*fields, SCORE_FIELD])
        writer.writeheader()
        writer.writerows({**row, SCORE_FIELD: scores[key]} for key, row in assignments.items())
    summary_files = []
    for grid, path in summary_paths.items():
        partial = path.with_suffix(".csv.partial")
        with partial.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, SUMMARY_FIELDS)
            writer.writeheader()
            writer.writerows(summaries[grid])
        summary_files.append((partial, path))
    with index_partial.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    table_partial.rename(table)
    for partial, path in summary_files:
        partial.rename(path)
    index_partial.rename(index)
    print(f"Tile histotyping scores: {table}", flush=True)
    for path in summary_paths.values():
        print(f"Cluster summary: {path}", flush=True)


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--clusters-csv", type=Path, required=True, help="Completed tile cluster assignment CSV")
    parser.add_argument("--pipeline-root", type=Path, required=True, help="Original prognosis batch directory")
    parser.add_argument("--output-root", type=Path, required=True, help="New directory for joined scores")
    parser.add_argument("--plan-only", action="store_true", help="Validate the complete join without writing")
    args = parser.parse_args(argv)
    try:
        run_join(args)
    except (OSError, ValueError) as error:
        parser.exit(1, f"Tile histotyping join error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    os.umask(0o077)
    main()