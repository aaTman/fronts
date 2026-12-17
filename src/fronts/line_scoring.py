"""Score drawn front lines against the analyst's lines.

Every score is a pair of sums, ``<name>_hit`` and ``<name>_all``, so the sums of many analyses can be added
(``total``) and then divided (``ratios``):

- ``line_recall``: analyst points with a drawn point within ``match_km``
- ``line_precision``: drawn points with an analyst point within ``match_km``
- ``type_<T>``: matched analyst points of type T whose nearest drawn point has type T
- ``side_<T>``: points of drawn type-T sections whose symbols face the analyst's side
- ``triple_point``: places where an analyst cold, warm and occluded front share an end, that have three
  drawn arms within ``junction_radius_km`` (``triple_point_typed`` also needs the three types nearby)
- ``other_junction``: the same for every other place where three analyst arms meet
- ``drawn_junction``: places where three drawn arms meet that are near an analyst junction of three arms
"""

import collections
import dataclasses
from collections.abc import Iterable

import numpy as np

from fronts import line_labels
from fronts.data.csb import FrontLine

TYPES = ["CF", "WF", "SF", "OF"]
Counts = dict[str, float]


@dataclasses.dataclass
class Drawing:
    """The lines drawn for one analysis.

    Attributes:
        sections: Stretches with one front type each. Their points are in drawing order.
        sides: "left" or "right" for each section: the side of the drawing order its symbols are on.
        lines: (longitudes, latitudes) of each unbroken line, used to count the arms at a junction.
    """

    sections: list[FrontLine]
    sides: list[str]
    lines: list[tuple[np.ndarray, np.ndarray]]


def dense_points(fronts: list[FrontLine]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Return points every 25 km along fronts: longitudes, latitudes, and the index into ``TYPES`` of each."""
    if not fronts:
        return np.empty(0), np.empty(0), np.empty(0, dtype=int)
    dense = [line_labels.resample(f.lon, f.lat, 25.0) for f in fronts]
    kinds = [np.full(len(d[0]), TYPES.index(f.front_type)) for f, d in zip(fronts, dense, strict=True)]
    return np.concatenate([d[0] for d in dense]), np.concatenate([d[1] for d in dense]), np.concatenate(kinds)


def is_three_arm(junction: line_labels.Junction) -> bool:
    """Return whether at least three arms meet at a junction."""
    return len(junction.ends) + 2 * len(junction.through) >= 3


def score(
    analyst: list[FrontLine],
    drawing: Drawing,
    match_km: float = 50.0,
    junction_radius_km: float = 75.0,
    drawn_join_km: float = 25.0,
) -> Counts:
    """Compare the drawn lines of one analysis with the analyst's fronts.

    Args:
        analyst: The analyst's fronts (types in ``TYPES`` only).
        drawing: The drawn lines.
        match_km: How close a drawn point and an analyst point must be to count as the same front.
        junction_radius_km: How close arms must come to a junction to count as meeting there.
        drawn_join_km: How close drawn line ends must be to each other to count as one place.

    Returns:
        The sums described in the module docstring.
    """
    counts: Counts = collections.defaultdict(float)
    a_lon, a_lat, a_type = dense_points(analyst)
    d_lon, d_lat, d_type = dense_points(drawing.sections)
    counts["line_recall_all"] = len(a_lon)
    counts["line_precision_all"] = len(d_lon)
    analyst_junctions = [j for j in line_labels.find_junctions(analyst, radius_km=50.0) if is_three_arm(j)]
    if len(a_lon) and len(d_lon):
        dist = line_labels.haversine_km(a_lon[:, None], a_lat[:, None], d_lon[None, :], d_lat[None, :])
        matched = dist.min(axis=1) <= match_km
        counts["line_recall_hit"] = float(matched.sum())
        counts["line_precision_hit"] = float((dist.min(axis=0) <= match_km).sum())
        same_type = d_type[dist.argmin(axis=1)] == a_type
        for k, front_type in enumerate(TYPES):
            counts[f"type_{front_type}_hit"] = float((same_type & matched & (a_type == k)).sum())
            counts[f"type_{front_type}_all"] = float((matched & (a_type == k)).sum())
    for section, side in zip(drawing.sections, drawing.sides, strict=True):
        same = [f for f in analyst if f.front_type == section.front_type]
        lon, lat = line_labels.resample(section.lon, section.lat, 25.0)
        agreement = line_labels.side_agreement(lon, lat, side, same, max_km=2 * match_km)
        if np.isfinite(agreement):
            counts[f"side_{section.front_type}_hit"] += agreement * len(lon)
            counts[f"side_{section.front_type}_all"] += len(lon)
    # Drawn lines can have few points. Arms are counted on closely spaced points, so a line that passes a
    # junction between two of its points still counts.
    dense_lines = [line_labels.resample(lon, lat, 25.0) for lon, lat in drawing.lines if len(lon) >= 2]
    for junction in analyst_junctions:
        name = "triple_point" if line_labels.junction_kind(junction, analyst) == "CF+OF+WF" else "other_junction"
        arms = line_labels.arms_at(junction.lon, junction.lat, dense_lines, junction_radius_km)
        near = line_labels.haversine_km(junction.lon, junction.lat, d_lon, d_lat) <= 2 * junction_radius_km
        typed = {TYPES[int(k)] for k in d_type[near]} >= {analyst[i].front_type for i, _ in junction.ends}
        counts[f"{name}_all"] += 1
        counts[f"{name}_hit"] += arms >= 3
        counts[f"{name}_typed_all"] += 1
        counts[f"{name}_typed_hit"] += arms >= 3 and typed
    as_fronts = [FrontLine("line", lon, lat) for lon, lat in drawing.lines if len(lon) >= 2]
    for junction in line_labels.find_junctions(as_fronts, radius_km=drawn_join_km) if as_fronts else []:
        if not is_three_arm(junction):
            continue
        near = [line_labels.haversine_km(junction.lon, junction.lat, j.lon, j.lat) for j in analyst_junctions]
        counts["drawn_junction_all"] += 1
        counts["drawn_junction_hit"] += float(bool(near) and min(near) <= 2 * junction_radius_km)
    return dict(counts)


def total(counts: Iterable[Counts]) -> Counts:
    """Add the counts of many analyses."""
    totals: Counts = collections.defaultdict(float)
    for one in counts:
        for key, value in one.items():
            totals[key] += value
    return dict(totals)


def ratios(totals: Counts) -> dict[str, float]:
    """Turn summed counts into scores between 0 and 1."""
    return {
        key[:-4]: round(totals[key] / totals[key[:-4] + "_all"], 4)
        for key in sorted(totals)
        if key.endswith("_hit") and totals[key[:-4] + "_all"]
    }
