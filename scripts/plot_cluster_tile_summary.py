"""Plot histotyping score distributions beside their nearest cluster tiles."""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import dataclass, field
from heapq import nsmallest
from itertools import chain
import json
from math import isfinite
import os
from pathlib import Path
from tempfile import TemporaryDirectory

if __package__:
    from .join_tile_histotyping import JOIN_FIELDS, SUMMARY_PERCENTILES, read_table
    from .summarize_prognosis import CUTOFF_10X, CUTOFF_40X
else:
    from join_tile_histotyping import JOIN_FIELDS, SUMMARY_PERCENTILES, read_table
    from summarize_prognosis import CUTOFF_10X, CUTOFF_40X


GRIDS = ("LOWRES", "HIGHRES")
PATIENT_CUTOFFS = {"LOWRES": float(CUTOFF_10X), "HIGHRES": float(CUTOFF_40X)}
TILE_SLOTS = 6
TILES_PER_PATIENT = 2
CLUSTERS_PER_PAGE = 6
BOX_FIELDS = {key: f"percentile-{percentile:02d}" for key, percentile in
              zip(("whislo", "q1", "med", "q3", "whishi"), SUMMARY_PERCENTILES)}


@dataclass(frozen=True, order=True)
class Tile:
    distance: float
    patient_id: str
    case: str
    name: str
    path: str = field(compare=False)


@dataclass
class ClusterTiles:
    size: int = 0
    candidates: dict[str, list[Tile]] = field(default_factory=dict)

    def add(self, tile):
        self.size += 1
        patient_tiles = self.candidates.setdefault(tile.patient_id, [])
        patient_tiles.append(tile)
        patient_tiles.sort()
        del patient_tiles[TILES_PER_PATIENT:]

    def selected(self):
        return nsmallest(TILE_SLOTS, chain.from_iterable(self.candidates.values()))


@dataclass(frozen=True)
class ClusterPanel:
    cluster: int
    size: int
    num_patients: int
    box: dict[str, float]
    slots: tuple[Path | None, ...]


@dataclass(frozen=True)
class GridFigure:
    num_patients: int
    panels: list[ClusterPanel]


def read_cluster_tiles(path):
    clusters = defaultdict(ClusterTiles)
    with read_table(path, (*JOIN_FIELDS, "cluster", "distance", "tile_path")) as (_, rows):
        for line, row in rows:
            patient, case, grid, name = (row[field] for field in JOIN_FIELDS)
            try:
                cluster = int(row["cluster"])
                distance = float(row["distance"])
            except ValueError as error:
                raise ValueError(f"Invalid cluster ID or centroid distance in {path}:{line}") from error
            if cluster < 0 or not isfinite(distance) or distance < 0:
                raise ValueError(f"Invalid cluster ID or centroid distance in {path}:{line}")
            if grid not in GRIDS or not all((patient, case, name, row["tile_path"])):
                raise ValueError(f"Invalid tile identity or path in {path}:{line}")
            clusters[grid, cluster].add(Tile(distance, patient, case, name, row["tile_path"]))
    return clusters


def resolve_input(root, name, label):
    if not isinstance(name, str) or not name:
        raise ValueError(f"Expected a relative {label} path")
    relative = Path(name)
    if relative.is_absolute() or ".." in relative.parts:
        raise ValueError(f"Expected a relative {label} path within {root}")
    resolved = (root / relative).resolve()
    if root not in resolved.parents:
        raise ValueError(f"Expected a relative {label} path within {root}")
    return resolved


def read_panels(path, clusters, tiles_root):
    panels = {}
    fields = ("cluster", "size", "num_patients", *BOX_FIELDS.values())
    with read_table(path, fields) as (_, rows):
        for line, row in rows:
            try:
                cluster, size, num_patients = (int(row[field]) for field in fields[:3])
                box = {key: float(row[field]) for key, field in BOX_FIELDS.items()}
            except ValueError as error:
                raise ValueError(f"Invalid score summary in {path}:{line}") from error
            percentiles = list(box.values())
            if not all(0 <= value <= 1 for value in percentiles) or percentiles != sorted(percentiles):
                raise ValueError(f"Expected ordered score percentiles in [0, 1] in {path}:{line}")
            tiles = clusters.get(cluster)
            if cluster in panels or tiles is None:
                raise ValueError(f"Duplicate or unobserved cluster in {path}:{line}")
            if size != tiles.size or num_patients != len(tiles.candidates):
                raise ValueError(f"Summary tile or patient count does not match joined rows in {path}:{line}")
            slots = [resolve_input(tiles_root, tile.path, "selected tile") for tile in tiles.selected()]
            slots.extend([None] * (TILE_SLOTS - len(slots)))
            panels[cluster] = ClusterPanel(cluster, size, num_patients, box, tuple(slots))
    if not panels or panels.keys() != clusters.keys():
        raise ValueError(f"Expected exactly one summary per observed cluster in {path}")
    return sorted(panels.values(), key=lambda panel: (panel.box["med"], panel.cluster))


def load_figures(histotyping_root, tiles_root):
    histotyping_root = histotyping_root.resolve()
    tiles_root = tiles_root.resolve()
    if not tiles_root.is_dir():
        raise ValueError(f"Tile root does not exist: {tiles_root}")
    index_path = histotyping_root / "histotyping_index.json"
    with index_path.open(encoding="utf-8") as stream:
        index = json.load(stream)
    try:
        table = index["table"]
        count = index["tile_count"]
        summary_files = index["cluster_summaries"]["files"]
    except (KeyError, TypeError) as error:
        raise ValueError(f"Missing tile table, count or summary entries in {index_path}") from error
    if not isinstance(summary_files, dict) or summary_files.keys() != set(GRIDS):
        raise ValueError(f"Expected LOWRES and HIGHRES summaries in {index_path}")

    clusters = read_cluster_tiles(resolve_input(histotyping_root, table, "joined table"))
    if type(count) is not int or count != sum(tiles.size for tiles in clusters.values()):
        raise ValueError(f"Tile count does not match joined rows in {index_path}")
    figures = {}
    for grid in GRIDS:
        grid_clusters = {cluster: tiles for (resolution, cluster), tiles in clusters.items() if resolution == grid}
        patients = {patient for tiles in grid_clusters.values() for patient in tiles.candidates}
        summary = resolve_input(histotyping_root, summary_files[grid], f"{grid} summary")
        figures[grid] = GridFigure(len(patients), read_panels(summary, grid_clusters, tiles_root))
    return figures


def panel_pages(panels):
    return [panels[start:start + CLUSTERS_PER_PAGE] for start in range(0, len(panels), CLUSTERS_PER_PAGE)]


def print_preview(grid, data):
    paths = [path for panel in data.panels for path in panel.slots if path is not None]
    empty_slots = len(data.panels) * TILE_SLOTS - len(paths)
    missing = sum(not path.is_file() for path in paths)
    print(f"{grid}: {len(data.panels)} clusters, {data.num_patients} patients, "
          f"{sum(panel.size for panel in data.panels)} scored tiles, {len(panel_pages(data.panels))} pages; "
          f"{len(paths)} selected tiles, {empty_slots} unassigned slots, {missing} missing selected images.")


def draw_page(figure, grid, panels, num_patients, page_label):
    from PIL import Image

    left, tile_left, right = 0.05, 0.22, 0.97
    gap = 0.003
    width = (right - tile_left - gap * (TILE_SLOTS - 1)) / TILE_SLOTS
    height = width * figure.get_figwidth() / figure.get_figheight()
    missing = unreadable = 0
    cutoff = PATIENT_CUTOFFS[grid]
    outline = {"color": "#353638", "linewidth": 0.8}
    figure.text(left, 0.976, f"{grid} cluster tile summary", va="top", fontsize=17, fontweight="bold")
    figure.text(left, 0.946, "Tile histotyping scores  |  Whiskers: 5th-95th percentiles  |  "
                f"Dashed line: patient-level cutoff {cutoff:.3f}\n"
                f"Each cluster shows up to {TILES_PER_PATIENT} tiles per patient to avoid overrepresentation. "
                "Unused slots are left blank.",
                va="top", fontsize=8.5, color="#43565a")
    figure.text(right, 0.018, page_label, ha="right", fontsize=8, color="#43565a")
    for position, panel in enumerate(panels):
        heading = 0.913 - position * 0.144
        bottom = heading - 0.021 - height
        figure.text(left, heading, f"Cluster {panel.cluster}", va="top", fontsize=10, fontweight="bold")
        figure.text(tile_left, heading, f"Patient frequency: {panel.num_patients}/{num_patients} "
                    f"({panel.num_patients / num_patients:.0%})  |  {panel.size:,} scored tiles", va="top", fontsize=8.5)
        plot = figure.add_axes((left, bottom, 0.145, height))
        plot.axvspan(0, cutoff, color="#def7df", linewidth=0, zorder=0)
        plot.axvspan(cutoff, 1, color="#fadada", linewidth=0, zorder=0)
        plot.axvline(cutoff, color="#6e7675", linestyle="--", linewidth=0.8, zorder=1)
        plot.bxp([panel.box], vert=False, showfliers=False, widths=0.18,
                 boxprops=outline, whiskerprops=outline, capprops=outline,
                 medianprops={"color": "#2c51c3", "linewidth": 1.2})
        plot.set(xlim=(0, 1), xticks=(0, 0.5, 1), yticks=())
        plot.tick_params(axis="x", labelsize=7, pad=2, length=2)
        plot.text(0.5, 0.92, f"Median score: {panel.box['med']:.2f}", transform=plot.transAxes,
                  ha="center", va="top", fontsize=7.5,
                  bbox={"boxstyle": "square,pad=0.18", "facecolor": "#e5e5e5", "edgecolor": "none"})
        for spine in plot.spines.values():
            spine.set_color("#747474")
            spine.set_linewidth(0.6)

        for rank, path in enumerate(panel.slots):
            axis = figure.add_axes((tile_left + rank * (width + gap), bottom, width, height),
                                   xticks=(), yticks=())
            for spine in axis.spines.values():
                spine.set_color("#e1e6e7")
                spine.set_linewidth(0.5)
            if path is None:
                continue
            try:
                with Image.open(path, formats=["PNG"]) as image:
                    rgb = image.convert("RGB")
            except FileNotFoundError:
                missing += 1
            except (OSError, ValueError, Image.DecompressionBombError):
                unreadable += 1
            else:
                axis.imshow(rgb, interpolation="antialiased")
    return missing, unreadable


def render_figures(output, figures):
    from matplotlib.backends.backend_pdf import PdfPages
    from matplotlib.figure import Figure

    output.mkdir(parents=True)
    with TemporaryDirectory(prefix=".render-", dir=output) as scratch:
        rendered = []
        for grid, data in figures.items():
            pages = panel_pages(data.panels)
            path = Path(scratch) / f"cluster_tile_boxplot_summary_{grid.lower()}.pdf"
            missing = unreadable = 0
            with PdfPages(path, metadata={"Title": f"{grid} cluster tile summary", "CreationDate": None}) as pdf:
                for page, panels in enumerate(pages, 1):
                    figure = Figure(figsize=(8.8, 11), facecolor="white")
                    page_missing, page_unreadable = draw_page(figure, grid, panels, data.num_patients,
                                                              f"{page} / {len(pages)}")
                    missing += page_missing
                    unreadable += page_unreadable
                    pdf.savefig(figure, dpi=300)
                    figure.clear()
            rendered.append((path, missing, unreadable))
        for path, missing, unreadable in rendered:
            published = output / path.name
            path.rename(published)
            print(f"{published} ({missing} missing, {unreadable} unreadable selected images; slots left blank).")


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--histotyping-root", type=Path, required=True, help="Completed histotyping output directory")
    parser.add_argument("--tiles-root", type=Path, required=True, help="Exported RGB tile directory")
    parser.add_argument("--output-root", type=Path, required=True, help="New local directory for the two PDFs")
    parser.add_argument("--plan-only", action="store_true", help="Validate input and report counts without writing PDFs")
    args = parser.parse_args(argv)
    try:
        histotyping_root = args.histotyping_root.expanduser().resolve()
        tiles_root = args.tiles_root.expanduser().resolve()
        output = args.output_root.expanduser()
        if output.exists() or output.is_symlink():
            raise ValueError(f"Use a new figure output directory: {output}")
        output = output.resolve()
        if histotyping_root in output.parents or tiles_root in output.parents:
            raise ValueError(f"Figure output must be outside the input directories: {output}")
        figures = load_figures(histotyping_root, tiles_root)
        for grid, data in figures.items():
            print_preview(grid, data)
        if args.plan_only:
            print("Preview only: no figures written.")
        else:
            render_figures(output, figures)
    except ImportError as error:
        parser.exit(1, f"Cluster figure error: {error}. Install requirements-figures.txt for PDF rendering.\n")
    except (OSError, ValueError) as error:
        parser.exit(1, f"Cluster figure error: {error}\n")
    except KeyboardInterrupt:
        parser.exit(130)


if __name__ == "__main__":
    os.umask(0o077)
    main()