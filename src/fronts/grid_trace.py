"""Rule step for the grid heads: trace the centerline, join lines at the junction map, and set type and side.

Every line that comes out starts and ends on a junction peak or on a free end of the centerline. Lines that meet at
a junction end on the same point.
"""

import collections

import numpy as np
import scipy.ndimage

from fronts import line_labels, line_scoring
from fronts.data.csb import FrontLine

NEIGHBOURS = [(dr, dc) for dr in (-1, 0, 1) for dc in (-1, 0, 1) if (dr, dc) != (0, 0)]


def farthest(cells: set[tuple[int, int]], start: tuple[int, int]) -> tuple[tuple[int, int], dict]:
    """Walk over connected cells from ``start`` and return the last cell reached and the parent of each cell."""
    parent: dict[tuple[int, int], tuple[int, int]] = {}
    seen = {start}
    queue = collections.deque([start])
    last = start
    while queue:
        last = queue.popleft()
        for dr, dc in NEIGHBOURS:
            cell = (last[0] + dr, last[1] + dc)
            if cell in cells and cell not in seen:
                seen.add(cell)
                parent[cell] = last
                queue.append(cell)
    return last, parent


def longest_path(cells: set[tuple[int, int]]) -> list[tuple[int, int]]:
    """Return the cells of the longest walk through a connected set of cells, from one end to the other."""
    end, _ = farthest(cells, next(iter(cells)))
    other, parent = farthest(cells, end)
    path = [other]
    while path[-1] != end:
        path.append(parent[path[-1]])
    return path


def trace(
    centre: np.ndarray,
    junctions: np.ndarray,
    arrows: np.ndarray,
    bands: np.ndarray,
    grid_lat: np.ndarray,
    grid_lon: np.ndarray,
    centre_threshold: float = 0.5,
    junction_threshold: float = 0.5,
    min_cells: int = 4,
    snap_cells: float = 5.0,
) -> line_scoring.Drawing:
    """Turn the three head outputs into lines.

    Args:
        centre: Centerline probability, dims (latitude, longitude).
        junctions: Junction probability, dims (kind, latitude, longitude).
        arrows: Symbol-side vector (east, north), dims (2, latitude, longitude).
        bands: Probability of each front type in ``line_scoring.TYPES`` order, dims (type, latitude, longitude).
        grid_lat: Latitude of each row, ascending and evenly spaced.
        grid_lon: Longitude of each column, ascending and evenly spaced, in 0 to 360.
        centre_threshold: Centerline cells at or above this are on a line.
        junction_threshold: Junction cells at or above this belong to a junction.
        min_cells: Lines shorter than this many cells are dropped.
        snap_cells: How far a line end may be from a junction and still be moved onto it, in cells.

    Returns:
        The drawing. Each line between two junctions is one section with one type. Its points are ordered so
        the symbols are on the left.
    """
    from skimage.morphology import skeletonize

    line = skeletonize(centre >= centre_threshold)
    blobs, n_blobs = scipy.ndimage.label(junctions.max(axis=0) >= junction_threshold, structure=np.ones((3, 3)))
    nodes = np.array(scipy.ndimage.center_of_mass(blobs > 0, blobs, range(1, n_blobs + 1))).reshape(-1, 2)
    cut = scipy.ndimage.binary_dilation(blobs > 0, structure=np.ones((3, 3)))
    pieces, n_pieces = scipy.ndimage.label(line & ~cut, structure=np.ones((3, 3)))
    sections, sides, lines = [], [], []
    for piece in range(1, n_pieces + 1):
        path = longest_path(set(map(tuple, np.argwhere(pieces == piece).tolist())))
        if len(path) < max(min_cells, 2):
            continue
        rows, cols = np.array(path, dtype=float).T
        rows, cols = (
            scipy.ndimage.gaussian_filter1d(rows, 1.0, mode="nearest"),
            scipy.ndimage.gaussian_filter1d(cols, 1.0, mode="nearest"),
        )
        points = np.column_stack([rows, cols])
        for end in (0, -1):
            if len(nodes):
                dist = np.hypot(*(nodes - points[end]).T)
                if dist.min() <= snap_cells:
                    points[end] = nodes[dist.argmin()]
        lat = grid_lat[0] + points[:, 0] * (grid_lat[1] - grid_lat[0])
        lon = grid_lon[0] + points[:, 1] * (grid_lon[1] - grid_lon[0])
        cell_rows, cell_cols = np.array(path).T
        east, north = line_labels.left_normals(lon, lat)
        if (
            np.nansum(east * arrows[0, cell_rows, cell_cols].mean())
            + np.nansum(north * arrows[1, cell_rows, cell_cols].mean())
            < 0
        ):
            lon, lat = lon[::-1], lat[::-1]
        kind = line_scoring.TYPES[int(bands[:, cell_rows, cell_cols].mean(axis=1).argmax())]
        sections.append(FrontLine(kind, lon, lat))
        sides.append("left")
        lines.append((lon, lat))
    return line_scoring.Drawing(sections, sides, lines)
