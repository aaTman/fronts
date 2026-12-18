"""Grid targets for the three front-line heads: centerline, junction map, and symbol-side arrows.

All targets sit on one latitude and longitude grid, the grid of the band head. Fronts are the polylines of an
analysis, in the analyst's point order. Symbols go on the left of that order.
"""

import numpy as np
import scipy.ndimage
import skimage.morphology

from fronts import line_labels, line_scoring
from fronts.data.csb import FrontLine

TRIPLE, OTHER_JOIN, FREE_END = 0, 1, 2
SPACING_KM = 5.0


def cells(front: FrontLine, grid_lat: np.ndarray, grid_lon: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return the row and column of the grid cell under each point of a densified front, and which lie in the grid."""
    lon, lat = line_labels.resample(front.lon, front.lat, SPACING_KM)
    rows = np.rint((lat - grid_lat[0]) / (grid_lat[1] - grid_lat[0])).astype(int)
    cols = np.rint((lon % 360.0 - grid_lon[0]) / (grid_lon[1] - grid_lon[0])).astype(int)
    inside = (rows >= 0) & (rows < len(grid_lat)) & (cols >= 0) & (cols < len(grid_lon))
    return rows, cols, inside


def drawn(fronts: list[FrontLine]) -> list[FrontLine]:
    """Return the fronts of the four types that have some length."""
    return [f for f in fronts if f.front_type in line_scoring.TYPES and np.ptp(f.lon) + np.ptp(f.lat) > 0]


def centerline(fronts: list[FrontLine], grid_lat: np.ndarray, grid_lon: np.ndarray) -> np.ndarray:
    """Draw all fronts as one line, one cell wide.

    Args:
        fronts: Fronts of one analysis. Troughs are left out.
        grid_lat: Latitude of each row, ascending and evenly spaced.
        grid_lon: Longitude of each column, ascending and evenly spaced, in 0 to 360.

    Returns:
        Float32 array, dims (latitude, longitude): 1 on a front line and 0 elsewhere.
    """
    mask = np.zeros((len(grid_lat), len(grid_lon)), dtype=bool)
    for front in drawn(fronts):
        rows, cols, inside = cells(front, grid_lat, grid_lon)
        mask[rows[inside], cols[inside]] = True
    return skimage.morphology.skeletonize(mask).astype(np.float32)


def junction_map(
    fronts: list[FrontLine], grid_lat: np.ndarray, grid_lon: np.ndarray, radius_km: float, dilation: int = 1
) -> np.ndarray:
    """Mark where fronts meet, one layer for each kind of place.

    Args:
        fronts: Fronts of one analysis. Troughs are left out.
        grid_lat: Latitude of each row, ascending and evenly spaced.
        grid_lon: Longitude of each column, ascending and evenly spaced, in 0 to 360.
        radius_km: How close front ends must be to count as meeting.
        dilation: How many cells each marked cell is widened by on every side.

    Returns:
        Float32 array, dims (kind, latitude, longitude), kinds ``TRIPLE`` (three or more arms),
        ``OTHER_JOIN`` (two arms), and ``FREE_END`` (one arm).
    """
    out = np.zeros((3, len(grid_lat), len(grid_lon)), dtype=bool)
    lines = drawn(fronts)
    for junction in line_labels.find_junctions(lines, radius_km) if lines else []:
        arms = len(junction.ends) + 2 * len(junction.through)
        kind = TRIPLE if arms >= 3 else OTHER_JOIN if arms == 2 else FREE_END
        row = int(np.rint((junction.lat - grid_lat[0]) / (grid_lat[1] - grid_lat[0])))
        col = int(np.rint((junction.lon % 360.0 - grid_lon[0]) / (grid_lon[1] - grid_lon[0])))
        if 0 <= row < len(grid_lat) and 0 <= col < len(grid_lon):
            out[kind, row, col] = True
    if dilation:
        out = scipy.ndimage.binary_dilation(out, structure=np.ones((1, 3, 3), dtype=bool), iterations=dilation)
    return out.astype(np.float32)


def side_arrows(fronts: list[FrontLine], grid_lat: np.ndarray, grid_lon: np.ndarray) -> np.ndarray:
    """Give each centerline cell a unit vector that points to the side the symbols are on.

    Args:
        fronts: Fronts of one analysis. Troughs are left out.
        grid_lat: Latitude of each row, ascending and evenly spaced.
        grid_lon: Longitude of each column, ascending and evenly spaced, in 0 to 360.

    Returns:
        Float32 array, dims (east or north, latitude, longitude). Zero off the centerline. Where fronts
        share a cell, the last one drawn wins.
    """
    out = np.zeros((2, len(grid_lat), len(grid_lon)), dtype=np.float32)
    on_line = centerline(fronts, grid_lat, grid_lon) > 0
    for front in drawn(fronts):
        lon, lat = line_labels.resample(front.lon, front.lat, SPACING_KM)
        east, north = line_labels.left_normals(lon, lat)
        rows = np.rint((lat - grid_lat[0]) / (grid_lat[1] - grid_lat[0])).astype(int)
        cols = np.rint((lon % 360.0 - grid_lon[0]) / (grid_lon[1] - grid_lon[0])).astype(int)
        keep = (rows >= 0) & (rows < len(grid_lat)) & (cols >= 0) & (cols < len(grid_lon))
        keep[keep] = on_line[rows[keep], cols[keep]]
        out[0, rows[keep], cols[keep]] = east[keep]
        out[1, rows[keep], cols[keep]] = north[keep]
    return out
