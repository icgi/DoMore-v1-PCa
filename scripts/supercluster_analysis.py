"""Analyze fitted tile clusters with Ward linkage, one resolution at a time."""

from __future__ import annotations

import argparse
import csv
from dataclasses import dataclass
from importlib.metadata import version
import json
from math import isfinite, sqrt
from numbers import Integral, Real
import os
from pathlib import Path
from platform import python_version

import numpy as np
from scipy.cluster.hierarchy import dendrogram, linkage, to_tree

if __package__:
    from .extract_uni_features import sha256_file
    from .join_tile_histotyping import read_table
    from .plot_cluster_tile_summary import BOX_FIELDS, GRIDS, PATIENT_CUTOFFS, resolve_input
else:
    from extract_uni_features import sha256_file
    from join_tile_histotyping import read_table
    from plot_cluster_tile_summary import BOX_FIELDS, GRIDS, PATIENT_CUTOFFS, resolve_input


FEATURE_WIDTH = 1024
DEFAULT_WEIGHT = 90.56
FIGURE_FORMATS = ("pdf", "png")
CENTER_FIELDS = ("cluster", *(str(index) for index in range(FEATURE_WIDTH)))
SCORE_FIELDS = tuple("median" if key == "med" else field for key, field in BOX_FIELDS.items())
MEMBERSHIP_FIELDS = ("source_resolution", "cluster", "supercluster", "leaf_order", "median_histotyping_score")


@dataclass(frozen=True)
class WardFit:
    merges: np.ndarray | None
    leaves: tuple[int, ...]
    groups: tuple[str, ...]
    weight: float
    requested_count: int | None


@dataclass(frozen=True)
class SuperclusterAnalysis:
    grid: str
    cluster_ids: tuple[int, ...]
    scores: tuple[tuple[float, ...], ...]
    fit: WardFit
    sources: dict[str, dict[str, str]]

    @property
    def group_count(self):
        return len(set(self.fit.groups))


def fit_superclusters(centers, medians, *, weight=DEFAULT_WEIGHT, n_superclusters=None):
    """Return the exact-count cut, with leaves and labels in display order."""
    centers = np.asarray(centers, dtype=float)
    medians = np.asarray(medians, dtype=float)
    count = len(medians) if medians.ndim == 1 else 0
    if count == 0 or centers.shape != (count, FEATURE_WIDTH):
        raise ValueError(f"Expected at least one {FEATURE_WIDTH}-coordinate center and one median per center")
    if not np.isfinite(centers).all():
        raise ValueError("Expected finite UNI centers")
    if not np.all((0 <= medians) & (medians <= 1)):
        raise ValueError("Expected finite median scores in [0, 1]")
    if isinstance(weight, bool) or not isinstance(weight, Real) or not isfinite(weight) or weight < 0:
        raise ValueError("Expected a finite nonnegative score weight")
    weight = float(weight)
    if n_superclusters is None:
        selected = min(8, max(1, round(sqrt(count))))
    else:
        if (isinstance(n_superclusters, bool) or not isinstance(n_superclusters, Integral)
                or not 1 <= n_superclusters <= count):
            raise ValueError(f"Expected an integer supercluster count in [1, {count}]")
        n_superclusters = selected = int(n_superclusters)
    if count == 1:
        return WardFit(None, (0,), ("G0",), weight, n_superclusters)

    features = np.column_stack((centers, weight * medians))
    merges = linkage(features, method="ward", metric="euclidean")
    root, nodes = to_tree(merges, rd=True)
    roots = {root.id}
    for merge_index in range(len(merges) - 1, count - selected - 1, -1):
        roots.remove(count + merge_index)
        roots.update(map(int, merges[merge_index, :2]))
    group_roots = {leaf: node_id for node_id in roots for leaf in nodes[node_id].pre_order()}
    leaves = tuple(root.pre_order())
    labels = {}
    groups = tuple(labels.setdefault(group_roots[leaf], f"G{len(labels)}") for leaf in leaves)
    return WardFit(merges, leaves, groups, weight, n_superclusters)


def read_centers(path):
    centers = {}
    with read_table(path, CENTER_FIELDS) as (fields, rows):
        if tuple(fields) != CENTER_FIELDS:
            raise ValueError(f"Unexpected UNI center header in {path}")
        for line, row in rows:
            try:
                cluster = int(row["cluster"])
                vector = [float(row[field]) for field in CENTER_FIELDS[1:]]
            except ValueError as error:
                raise ValueError(f"Invalid center in {path}:{line}") from error
            if cluster < 0 or cluster in centers or not all(map(isfinite, vector)):
                raise ValueError(f"Invalid or duplicate center in {path}:{line}")
            centers[cluster] = vector
    return centers


def read_score_summaries(path):
    summaries = {}
    tile_count = 0
    with read_table(path, ("cluster", "size", *SCORE_FIELDS)) as (_, rows):
        for line, row in rows:
            try:
                cluster, size = int(row["cluster"]), int(row["size"])
                scores = tuple(float(row[field]) for field in SCORE_FIELDS)
            except ValueError as error:
                raise ValueError(f"Invalid score summary in {path}:{line}") from error
            if cluster < 0 or cluster in summaries or size < 1:
                raise ValueError(f"Invalid or duplicate score summary in {path}:{line}")
            if not all(0 <= score <= 1 for score in scores) or scores != tuple(sorted(scores)):
                raise ValueError(f"Expected finite ordered summary scores in [0, 1] in {path}:{line}")
            summaries[cluster] = scores
            tile_count += size
    return summaries, tile_count


def analyze_run(run_root, grid, *, clusters_root=None, histotyping_root=None,
                weight=DEFAULT_WEIGHT, n_superclusters=None):
    """Read a completed grid, pair runs by digest, and fit Ward superclusters."""
    if grid not in GRIDS:
        raise ValueError(f"Expected source resolution in {GRIDS}, got {grid!r}")
    run_root = Path(run_root)
    clusters_root = Path(clusters_root if clusters_root is not None else run_root / "clusters").resolve()
    histotyping_root = Path(histotyping_root if histotyping_root is not None else run_root / "histotyping").resolve()
    cluster_index = resolve_input(clusters_root, "cluster_index.json", "cluster index")
    histotyping_index = resolve_input(histotyping_root, "histotyping_index.json", "histotyping index")
    try:
        cluster_meta = json.loads(cluster_index.read_text(encoding="utf-8"))
        histotyping_meta = json.loads(histotyping_index.read_text(encoding="utf-8"))
        grid_meta = cluster_meta["center_sets"][grid]
        expected_center_hash = grid_meta["sha256"]
        summary_name = histotyping_meta["cluster_summaries"]["files"][grid]
        expected_assignment_hash = histotyping_meta["clusters_csv_sha256"]
        assignment_name = cluster_meta["assignments"]
        expected_clusters, expected_tiles = grid_meta["cluster_count"], grid_meta["tile_count"]
    except (KeyError, TypeError, json.JSONDecodeError) as error:
        raise ValueError(f"Missing or invalid {grid} metadata in {cluster_index} or {histotyping_index}") from error
    if assignment_name != "tile_clusters.csv":
        raise ValueError(f"Expected tile_clusters.csv in {cluster_index}")

    paths = {
        "cluster_index": cluster_index,
        "histotyping_index": histotyping_index,
        "assignments": resolve_input(clusters_root, assignment_name, "assignment CSV"),
        "centers": resolve_input(clusters_root, f"tile-cluster-centers_uni_kmeans-{grid.lower()}.csv", "centers CSV"),
        "summary": resolve_input(histotyping_root, summary_name, "score summary CSV"),
    }
    sources = {name: {"path": str(path), "sha256": sha256_file(path)} for name, path in paths.items()}
    if sources["centers"]["sha256"] != expected_center_hash:
        raise ValueError(f"Center digest does not match {cluster_index}: {paths['centers']}")
    if sources["assignments"]["sha256"] != expected_assignment_hash:
        raise ValueError(f"Assignment digest does not match {histotyping_index}: {paths['assignments']}")

    centers = read_centers(paths["centers"])
    summaries, tile_count = read_score_summaries(paths["summary"])
    if not centers or centers.keys() != summaries.keys():
        raise ValueError(f"Expected exactly one score summary per {grid} center")
    if len(centers) != expected_clusters or tile_count != expected_tiles:
        raise ValueError(f"Center or summary tile counts do not match {grid} metadata in {cluster_index}")
    cluster_ids = tuple(sorted(centers))
    scores = tuple(summaries[cluster] for cluster in cluster_ids)
    fit = fit_superclusters([centers[cluster] for cluster in cluster_ids], [score[2] for score in scores],
                           weight=weight, n_superclusters=n_superclusters)
    return SuperclusterAnalysis(grid, cluster_ids, scores, fit, sources)


def plot_superclusters(analysis, *, show_patient_reference=True):
    """Render aligned Ward branches, group labels, and saved score percentiles."""
    import matplotlib.pyplot as plt

    fit = analysis.fit
    count = len(fit.leaves)
    figure, (tree_axis, score_axis) = plt.subplots(
        1, 2, sharey=True, figsize=(10, max(3.5, 1.65 + 0.21 * count)),
        gridspec_kw={"width_ratios": (1, 1.75)}, layout="constrained",
    )
    if fit.merges is None:
        tree_axis.text(0.5, 0.5, "Single input cluster", ha="center", va="center", transform=tree_axis.transAxes)
        tree_axis.set_xticks([])
    else:
        tree = dendrogram(fit.merges, no_plot=True, color_threshold=0)
        for distances, rows in zip(tree["dcoord"], tree["icoord"]):
            tree_axis.plot(distances, rows, color="#344a50", linewidth=0.9)
        max_height = fit.merges[-1, 2]
        tree_axis.set_xlim(1.05 * max_height if max_height else 1, 0)
        tree_axis.set_xlabel("Ward merge height")
    tree_axis.set_title("Ward dendrogram", loc="left")
    tree_axis.tick_params(axis="y", left=False, labelleft=False)
    tree_axis.spines["right"].set_visible(False)
    tree_axis.spines["top"].set_visible(False)

    positions = 5 + 10 * np.arange(count)
    boxes = [dict(zip(BOX_FIELDS, analysis.scores[leaf])) for leaf in fit.leaves]
    score_axis.bxp(boxes, positions=positions, widths=6, vert=False, manage_ticks=False,
                   showfliers=False, patch_artist=True,
                   boxprops={"facecolor": "#ade0d7", "edgecolor": "#246860"},
                   medianprops={"color": "#163b36"})
    score_axis.set_yticks(positions, [f"{group} | {analysis.cluster_ids[leaf]}"
                                     for leaf, group in zip(fit.leaves, fit.groups)])
    score_axis.tick_params(axis="y", labelleft=True, length=0, labelsize=8)
    score_axis.set_ylim(10 * count, 0)
    score_axis.set_xlim(0, 1)
    score_axis.set_xlabel("Histotyping score")
    score_axis.set_title("Score distribution by cluster", loc="left")
    score_axis.grid(axis="x", alpha=0.2)
    if show_patient_reference:
        cutoff = PATIENT_CUTOFFS[analysis.grid]
        score_axis.axvline(cutoff, color="#9b5335", linestyle="--", linewidth=1)
        score_axis.set_title(f"Patient-level reference: {cutoff:.3f}", loc="right", color="#9b5335", fontsize=8)
    figure.suptitle(f"{analysis.grid}: {count} tile clusters, {analysis.group_count} superclusters")
    return figure


def save_superclusters(analysis, figure, output_root, *, figure_format="pdf"):
    """Publish membership, a figure, and provenance in a fresh grid directory."""
    if figure_format not in FIGURE_FORMATS:
        raise ValueError(f"Expected figure format in {FIGURE_FORMATS}, got {figure_format!r}")
    grid = analysis.grid.lower()
    output = Path(output_root).expanduser() / grid
    output.mkdir(parents=True, mode=0o700)
    stem = f"superclusters_{grid}"
    csv_path = output / f"{stem}.csv"
    figure_path = output / f"{stem}.{figure_format}"
    json_path = output / f"{stem}.json"
    fit = analysis.fit
    with csv_path.open("x", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(MEMBERSHIP_FIELDS)
        for order, (leaf, group) in enumerate(zip(fit.leaves, fit.groups), start=1):
            writer.writerow((analysis.grid, analysis.cluster_ids[leaf], group, order, analysis.scores[leaf][2]))
    with figure_path.open("xb") as stream:
        figure.savefig(stream, format=figure_format)

    metadata = {
        "source_resolution": analysis.grid,
        "method": "ward",
        "metric": "euclidean",
        "input_features": "raw UNI centroid coordinates followed by weight * median histotyping score",
        "weight": fit.weight,
        "count_policy": "scaled" if fit.requested_count is None else "override",
        "scaled_count_rule": "min(8, max(1, round(sqrt(n))))",
        "cut_rule": "reverse the latest k-1 merges in linkage row order",
        "input_cluster_count": len(analysis.cluster_ids),
        "requested_superclusters": fit.requested_count,
        "actual_superclusters": analysis.group_count,
        "sources": analysis.sources,
        "analysis_sha256": sha256_file(Path(__file__)),
        "python": python_version(),
        "packages": {name: version(name) for name in ("numpy", "scipy", "matplotlib")},
        "outputs": {"membership_csv": csv_path.name, f"figure_{figure_format}": figure_path.name},
    }
    partial = json_path.with_suffix(".json.partial")
    with partial.open("x", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2)
        stream.write("\n")
    partial.rename(json_path)
    return output


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-root", type=Path, required=True, help="Completed interpretability run directory")
    parser.add_argument("--clusters-root", type=Path, help="Override RUN_ROOT/clusters")
    parser.add_argument("--histotyping-root", type=Path, help="Override RUN_ROOT/histotyping")
    parser.add_argument("--output-root", type=Path, help="Output parent directory (default: RUN_ROOT/superclusters)")
    parser.add_argument("--grid", type=str.upper, choices=(*GRIDS, "BOTH"), default="BOTH")
    parser.add_argument("--weight", type=float, default=DEFAULT_WEIGHT, help="Median score weight (default: %(default)s)")
    parser.add_argument("--n-superclusters", type=int, help="Override the adaptive count for each selected grid")
    parser.add_argument("--figure-format", choices=FIGURE_FORMATS, default="pdf")
    parser.add_argument("--hide-patient-reference", action="store_true", help="Omit the patient-level reference line")
    args = parser.parse_args(argv)
    run_root = args.run_root.expanduser()
    output = args.output_root.expanduser() if args.output_root is not None else run_root / "superclusters"
    grids = GRIDS if args.grid == "BOTH" else (args.grid,)
    try:
        for grid in grids:
            destination = output / grid.lower()
            if destination.exists() or destination.is_symlink():
                raise FileExistsError(f"Use a new {grid} output directory: {destination}")
        analyses = [analyze_run(run_root, grid, clusters_root=args.clusters_root,
                                histotyping_root=args.histotyping_root, weight=args.weight,
                                n_superclusters=args.n_superclusters) for grid in grids]

        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        for analysis in analyses:
            figure = plot_superclusters(analysis, show_patient_reference=not args.hide_patient_reference)
            try:
                saved = save_superclusters(analysis, figure, output, figure_format=args.figure_format)
            finally:
                plt.close(figure)
            print(f"{analysis.grid}: {len(analysis.cluster_ids)} input clusters -> "
                  f"{analysis.group_count} superclusters; saved to {saved}")
    except (ImportError, OSError, ValueError) as error:
        parser.exit(1, f"Supercluster error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    os.umask(0o077)
    main()