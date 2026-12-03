"""Tile geometry and image extraction adapted from scan-tiling version-1."""

from collections import defaultdict
from dataclasses import dataclass
from math import ceil, floor

import cv2
import numpy as np
from shapely.geometry import MultiPolygon, Point, Polygon, box
from shapely.prepared import prep


@dataclass
class Rectangle:
    left: int
    top: int
    width: int
    height: int

    @property
    def polygon(self):
        return box(self.left, self.top, self.left + self.width, self.top + self.height)

    def edge_points(self):
        right, bottom = self.left + self.width, self.top + self.height
        mid_col, mid_row = self.left + self.width // 2, self.top + self.height // 2
        return (
            Point(self.left, self.top), Point(right, self.top),
            Point(self.left, bottom), Point(right, bottom),
            Point(mid_col, self.top), Point(self.left, mid_row),
            Point(right, mid_row), Point(mid_col, bottom),
        )

    def split(self, size):
        if self.width > self.height:
            first = (self.width // size // 2) * size
            yield Rectangle(self.left, self.top, first, self.height)
            yield Rectangle(self.left + first, self.top, self.width - first, self.height)
        else:
            first = (self.height // size // 2) * size
            yield Rectangle(self.left, self.top, self.width, first)
            yield Rectangle(self.left, self.top + first, self.width, self.height - first)


def read_mask(path):
    return cv2.imread(str(path), cv2.IMREAD_GRAYSCALE)


def tile_size_at_mpp(mpp_x, mpp_y, desired_size, target_mpp):
    average_mpp = (float(mpp_x) + float(mpp_y)) / 2
    return 2 * round(0.5 * float(target_mpp) / average_mpp * desired_size)


def mask_polygons(mask, downsample):
    contours, hierarchy = cv2.findContours(mask, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        return None

    holes = defaultdict(list)
    for contour, (_, _, _, parent) in zip(contours, hierarchy[0]):
        if parent != -1 and cv2.contourArea(contour) >= 10:
            holes[parent].append(contour[:, 0, :] * downsample)

    polygons = []
    for index, (contour, (_, _, _, parent)) in enumerate(zip(contours, hierarchy[0])):
        if parent == -1 and cv2.contourArea(contour) >= 10:
            polygon = Polygon(contour[:, 0, :] * downsample, holes[index])
            polygons.append(polygon if polygon.is_valid else polygon.buffer(0.0001))
    return MultiPolygon(polygons) if polygons else None


def tile_centers(rectangle, size, polygons):
    can_split = max(rectangle.width, rectangle.height) > size
    if polygons.contains_properly(rectangle.polygon) or (
        not can_split and all(polygons.contains(point) for point in rectangle.edge_points())
    ):
        for row in range(rectangle.top, rectangle.top + rectangle.height, size):
            for col in range(rectangle.left, rectangle.left + rectangle.width, size):
                yield [col + size // 2, row + size // 2]
    elif can_split and polygons.intersects(rectangle.polygon):
        for half in rectangle.split(size):
            yield from tile_centers(half, size, polygons)


def centers_from_mask(mask, downsample, size):
    polygons = mask_polygons(mask, downsample)
    if polygons is None:
        return []
    left, top, right, bottom = polygons.bounds
    left, top = floor(left / size) * size, floor(top / size) * size
    right, bottom = ceil(right / size) * size, ceil(bottom / size) * size
    return list(tile_centers(Rectangle(left, top, right - left, bottom - top), size, prep(polygons)))


def extract_tiles(slide_path, plan, output):
    import openslide

    size, = plan["tile_sizes"].values()
    half_size = size // 2
    desired_size = plan["desired_size"]
    bounds = plan["bounds"]
    method = cv2.INTER_AREA if size > desired_size else cv2.INTER_CUBIC

    with openslide.OpenSlide(str(slide_path)) as slide:
        width, height = slide.dimensions
        if (bounds["x"] < 0 or bounds["y"] < 0 or
                bounds["x"] + bounds["width"] > width or bounds["y"] + bounds["height"] > height):
            raise ValueError(f"Plan bounds do not fit the slide: {slide_path}")
        output.mkdir(parents=True)
        for index, (col, row) in enumerate(plan["locations"]):
            origin = (bounds["x"] + col - half_size, bounds["y"] + row - half_size)
            tile = slide.read_region(origin, 0, (size, size)).convert("RGB")
            path = output / f"tile_{index:06d}_x{col}_y{row}.png"
            if size == desired_size:
                tile.save(path)
            else:
                bgr = cv2.cvtColor(np.asarray(tile), cv2.COLOR_RGB2BGR)
                resized = cv2.resize(bgr, (desired_size, desired_size), interpolation=method)
                if not cv2.imwrite(str(path), resized):
                    raise OSError(f"Could not write tile: {path}")