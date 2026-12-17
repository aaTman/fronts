"""Measure what analyst-drawn front lines record beyond position and type.

A spline head needs two things the raster labels do not have: the side of each front its symbols go on, and
the places where fronts meet (triple points). These functions read both from ordered front polylines:

- ``left_minus_right`` and ``leftward_motion_km`` test whether the point order of a front fixes its symbol
  side, by measuring the air on each side of the line and the way the line moves.
- ``find_junctions`` finds the places where front ends meet.

"Left" always means left of the direction of travel from a line's first point to its last.
"""

import dataclasses

import numpy as np
import scipy.ndimage
import scipy.sparse
import scipy.sparse.csgraph

from fronts.data.csb import FrontLine

EARTH_RADIUS_KM = 6371.0


@dataclasses.dataclass
class Junction:
    """A place where front ends meet, or a single free end.

    Attributes:
        lon: Mean longitude of the ends.
        lat: Mean latitude of the ends.
        ends: (front index, 0 for its first point or -1 for its last) for each end at this place.
        through: Indexes of fronts that pass this place without ending here.
    """

    lon: float
    lat: float
    ends: list[tuple[int, int]]
    through: list[int]


def haversine_km(
    lon1: np.ndarray | float, lat1: np.ndarray | float, lon2: np.ndarray | float, lat2: np.ndarray | float
) -> np.ndarray:
    """Return great-circle distances (km) between two sets of points given in degrees."""
    lon1, lat1, lon2, lat2 = (np.radians(x) for x in (lon1, lat1, lon2, lat2))
    a = np.sin((lat2 - lat1) / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin((lon2 - lon1) / 2) ** 2
    return 2 * EARTH_RADIUS_KM * np.arcsin(np.sqrt(np.clip(a, 0, 1)))


def resample(lon: np.ndarray, lat: np.ndarray, spacing_km: float) -> tuple[np.ndarray, np.ndarray]:
    """Return points spaced evenly along a polyline, including both ends.

    Args:
        lon: Longitudes of the polyline's points.
        lat: Latitudes of the polyline's points.
        spacing_km: About how far apart the output points are.

    Returns:
        Longitudes and latitudes. A line that crosses the date line carries on past 180 instead of jumping.
    """
    lon = np.unwrap(lon, period=360.0)
    dist = np.concatenate([[0.0], np.cumsum(haversine_km(lon[:-1], lat[:-1], lon[1:], lat[1:]))])
    targets = np.linspace(0.0, dist[-1], max(2, round(dist[-1] / spacing_km) + 1))
    return np.interp(targets, dist, lon), np.interp(targets, dist, lat)


def left_normals(lon: np.ndarray, lat: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Return unit vectors (east, north components) pointing left of the direction of travel."""
    east = np.gradient(lon) * np.cos(np.radians(lat))
    north = np.gradient(lat)
    length = np.hypot(east, north)
    with np.errstate(invalid="ignore"):
        return -north / length, east / length


def offset_points(
    lon: np.ndarray, lat: np.ndarray, east_km: np.ndarray, north_km: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Move points by the given distances (km) east and north."""
    new_lat = lat + np.degrees(north_km / EARTH_RADIUS_KM)
    new_lon = lon + np.degrees(east_km / (EARTH_RADIUS_KM * np.cos(np.radians(lat))))
    return new_lon, new_lat


def sample_grid(
    grid: np.ndarray, grid_lat: np.ndarray, grid_lon: np.ndarray, lon: np.ndarray, lat: np.ndarray
) -> np.ndarray:
    """Interpolate a field at points.

    Args:
        grid: Field values, dims (latitude, longitude).
        grid_lat: Latitude of each row, ascending and evenly spaced.
        grid_lon: Longitude of each column, ascending and evenly spaced, in 0 to 360.
        lon: Longitudes of the points, in any 360-degree range.
        lat: Latitudes of the points.

    Returns:
        Bilinear values at the points. Points off the grid give NaN.
    """
    rows = (lat - grid_lat[0]) / (grid_lat[1] - grid_lat[0])
    cols = (lon % 360.0 - grid_lon[0]) / (grid_lon[1] - grid_lon[0])
    inside = (rows >= 0) & (rows <= len(grid_lat) - 1) & (cols >= 0) & (cols <= len(grid_lon) - 1)
    values = np.full(len(lon), np.nan)
    values[inside] = scipy.ndimage.map_coordinates(grid, [rows[inside], cols[inside]], order=1)
    return values


def left_minus_right(
    grid: np.ndarray,
    grid_lat: np.ndarray,
    grid_lon: np.ndarray,
    front: FrontLine,
    offset_km: float,
    spacing_km: float = 50.0,
) -> float:
    """Return the mean of a field left of a front minus its mean right of the front.

    Args:
        grid: Field values, dims (latitude, longitude). A temperature-like field shows which side is warm.
        grid_lat: Latitude of each row (see ``sample_grid``).
        grid_lon: Longitude of each column (see ``sample_grid``).
        front: The front. It needs at least two points.
        offset_km: How far either side of the line the field is sampled.
        spacing_km: Distance between sample points along the line.

    Returns:
        The mean difference over the points where both sides are on the grid, or NaN if there are none.
    """
    lon, lat = resample(front.lon, front.lat, spacing_km)
    east, north = left_normals(lon, lat)
    left = sample_grid(grid, grid_lat, grid_lon, *offset_points(lon, lat, east * offset_km, north * offset_km))
    right = sample_grid(grid, grid_lat, grid_lon, *offset_points(lon, lat, -east * offset_km, -north * offset_km))
    difference = (left - right)[np.isfinite(left - right)]
    return float(difference.mean()) if difference.size else float("nan")


def leftward_motion_km(front: FrontLine, later: list[FrontLine], max_km: float, spacing_km: float = 50.0) -> float:
    """Return how far a front moved toward its left by a later time.

    Each point of the front is matched to the nearest point of the later fronts.

    Args:
        front: The front now. It needs at least two points.
        later: Fronts at the later time. Pass only the ones that may be the same front (same type).
        max_km: Matches farther away than this do not count.
        spacing_km: Distance between points along the lines.

    Returns:
        Mean displacement toward the left (negative means it moved right), or NaN with no match in reach.
    """
    if not later:
        return float("nan")
    lon, lat = resample(front.lon, front.lat, spacing_km)
    east, north = left_normals(lon, lat)
    dense = [resample(f.lon, f.lat, spacing_km) for f in later]
    later_lon = np.concatenate([d[0] for d in dense])
    later_lat = np.concatenate([d[1] for d in dense])
    dist = haversine_km(lon[:, None], lat[:, None], later_lon[None, :], later_lat[None, :])
    nearest = dist.argmin(axis=1)
    close = (dist.min(axis=1) <= max_km) & np.isfinite(east)
    if not close.any():
        return float("nan")
    dlon = (later_lon[nearest] - lon + 180.0) % 360.0 - 180.0
    moved_east = np.radians(dlon) * EARTH_RADIUS_KM * np.cos(np.radians(lat))
    moved_north = np.radians(later_lat[nearest] - lat) * EARTH_RADIUS_KM
    return float((moved_east * east + moved_north * north)[close].mean())


def find_junctions(fronts: list[FrontLine], radius_km: float, spacing_km: float = 25.0) -> list[Junction]:
    """Group the ends of fronts that meet.

    Ends within ``radius_km`` of each other, directly or through other ends, form one junction. A front
    that passes within ``radius_km`` of a junction without ending there is listed as going through it.

    Args:
        fronts: Fronts of one analysis, each with at least two points.
        radius_km: How close two ends must be to count as meeting.
        spacing_km: Spacing of the points used to test whether a front passes a junction.

    Returns:
        One junction per group of ends. A free end is a junction with one end and nothing going through.
    """
    ends = [(i, end) for i in range(len(fronts)) for end in (0, -1)]
    lon = np.array([fronts[i].lon[end] for i, end in ends])
    lat = np.array([fronts[i].lat[end] for i, end in ends])
    near = haversine_km(lon[:, None], lat[:, None], lon[None, :], lat[None, :]) <= radius_km
    n_groups, labels = scipy.sparse.csgraph.connected_components(scipy.sparse.csr_array(near), directed=False)
    dense = [resample(f.lon, f.lat, spacing_km) for f in fronts]
    junctions = []
    for group in range(n_groups):
        members = np.flatnonzero(labels == group)
        ending = {ends[m][0] for m in members}
        through = [
            i
            for i, (front_lon, front_lat) in enumerate(dense)
            if i not in ending
            and haversine_km(lon[members, None], lat[members, None], front_lon[None, :], front_lat[None, :]).min()
            <= radius_km
        ]
        mean_lon = float(lon[members[0]] + ((lon[members] - lon[members[0]] + 180.0) % 360.0 - 180.0).mean())
        junctions.append(Junction(mean_lon, float(lat[members].mean()), [ends[m] for m in members], through))
    return junctions


def join_ends(fronts: list[FrontLine], radius_km: float) -> list[FrontLine]:
    """Move front ends that nearly meet to one shared point.

    Args:
        fronts: Fronts of one analysis, each with at least two points.
        radius_km: How close two ends must be to count as meeting.

    Returns:
        Copies of the fronts. Ends that form one junction all sit on the junction's mean point.
    """
    joined = [FrontLine(f.front_type, f.lon.copy(), f.lat.copy()) for f in fronts]
    for junction in find_junctions(fronts, radius_km) if fronts else []:
        if len(junction.ends) > 1:
            for i, end in junction.ends:
                joined[i].lon[end], joined[i].lat[end] = junction.lon, junction.lat
    return joined


def junction_kind(junction: Junction, fronts: list[FrontLine]) -> str:
    """Name a junction by the types of the fronts that meet there.

    Args:
        junction: The junction.
        fronts: The fronts ``junction`` indexes into.

    Returns:
        The types of the ending fronts in alphabetical order joined by "+", e.g. "CF+OF+WF". If other
        fronts go through, their types follow after " on ", e.g. "TROF on CF".
    """
    kind = "+".join(sorted(fronts[i].front_type for i, _ in junction.ends))
    if junction.through:
        kind += " on " + "+".join(sorted(fronts[i].front_type for i in junction.through))
    return kind


def rasterize_bands(
    fronts: list[FrontLine], types: list[str], grid_lat: np.ndarray, grid_lon: np.ndarray, dilation: int
) -> np.ndarray:
    """Draw fronts onto a grid as one band per front type, the way the training labels are made.

    Args:
        fronts: Fronts of one analysis. Types not in ``types`` are left out.
        types: Front type of each output layer.
        grid_lat: Latitude of each row, ascending and evenly spaced.
        grid_lon: Longitude of each column, ascending and evenly spaced, in 0 to 360.
        dilation: How many cells each line is widened by on every side.

    Returns:
        Float array, dims (type, latitude, longitude): 1 in a band and 0 elsewhere. Bands of different
        types may overlap where fronts meet.
    """
    bands = np.zeros((len(types), len(grid_lat), len(grid_lon)), dtype=bool)
    for front in fronts:
        if front.front_type not in types:
            continue
        lon, lat = resample(front.lon, front.lat, spacing_km=5.0)
        rows = np.rint((lat - grid_lat[0]) / (grid_lat[1] - grid_lat[0])).astype(int)
        cols = np.rint((lon % 360.0 - grid_lon[0]) / (grid_lon[1] - grid_lon[0])).astype(int)
        inside = (rows >= 0) & (rows < len(grid_lat)) & (cols >= 0) & (cols < len(grid_lon))
        bands[types.index(front.front_type), rows[inside], cols[inside]] = True
    if dilation:
        square = np.ones((1, 3, 3), dtype=bool)
        bands = scipy.ndimage.binary_dilation(bands, structure=square, iterations=dilation)
    return bands.astype(np.float32)


def coverage(lon: np.ndarray, lat: np.ndarray, ref_lon: np.ndarray, ref_lat: np.ndarray, max_km: float) -> float:
    """Return the share of points that lie within ``max_km`` of any reference point (0 with no reference)."""
    if not len(ref_lon):
        return 0.0
    dist = haversine_km(lon[:, None], lat[:, None], ref_lon[None, :], ref_lat[None, :])
    return float((dist.min(axis=1) <= max_km).mean())


def side_agreement(
    lon: np.ndarray, lat: np.ndarray, side: str, analyst: list[FrontLine], max_km: float = 100.0
) -> float:
    """Return how much of a drawn line has its symbols on the side the analyst put them.

    The analyst's symbols are taken to be on the left of the analyst's point order. Each point of the drawn
    line is compared with the nearest analyst point.

    Args:
        lon: Longitudes of the drawn line, in order.
        lat: Latitudes of the drawn line, in order.
        side: "left" or "right": the side of the drawn line its symbols are on.
        analyst: Analyst fronts to compare with. Pass only fronts of the drawn line's type.
        max_km: Points farther than this from every analyst front are not counted. Points with no direction
            (a drawn line of zero length) are not counted.

    Returns:
        Share of the counted points whose symbols face the analyst's side, or NaN if no point is counted.
    """
    if not analyst:
        return float("nan")
    dense = [resample(f.lon, f.lat, spacing_km=25.0) for f in analyst]
    normals = [left_normals(*d) for d in dense]
    ref_lon, ref_lat = (np.concatenate([d[k] for d in dense]) for k in (0, 1))
    ref_east, ref_north = (np.concatenate([n[k] for n in normals]) for k in (0, 1))
    sign = 1.0 if side == "left" else -1.0
    east, north = left_normals(lon, lat)
    dist = haversine_km(lon[:, None], lat[:, None], ref_lon[None, :], ref_lat[None, :])
    nearest = dist.argmin(axis=1)
    close = (dist.min(axis=1) <= max_km) & np.isfinite(east)
    if not close.any():
        return float("nan")
    return float(((sign * (east * ref_east[nearest] + north * ref_north[nearest])) > 0)[close].mean())


def arms_at(lon: float, lat: float, lines: list[tuple[np.ndarray, np.ndarray]], radius_km: float) -> int:
    """Count the line arms that meet at a place.

    Args:
        lon: Longitude of the place.
        lat: Latitude of the place.
        lines: (longitudes, latitudes) of each line, with points closer together than ``radius_km``.
        radius_km: How close a line must come to count.

    Returns:
        One arm for each line end within ``radius_km``, and two for each line that passes within
        ``radius_km`` without ending there.
    """
    arms = 0
    for line_lon, line_lat in lines:
        dist = haversine_km(lon, lat, line_lon, line_lat)
        ends = int(dist[0] <= radius_km) + int(dist[-1] <= radius_km)
        arms += ends if ends else 2 * int(dist.min() <= radius_km)
    return arms
