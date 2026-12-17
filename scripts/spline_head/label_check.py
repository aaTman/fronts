# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "scipy>=1.13", "xarray>=2024.9,<2025", "zarr>=2.18,<3"]
# ///
"""Check what the WPC front lines record: symbol side, junctions, and how many lines there are.

It answers three questions for a spline head:

1. Does the point order of a front fix the side its symbols go on? For each front it measures the 850 hPa
   equivalent potential temperature left minus right of the line, and how far the line moved to its left
   in the next 3 hours.
2. Do fronts that meet share an end point? It groups front ends that lie close together and counts each
   kind of junction.
3. How many fronts and points does one analysis hold?

Usage:
    PYTHONPATH=src uv run scripts/spline_head/label_check.py --csb data/csb_raw --era5 data/era5_wb2 \
        --years 2019 --out out/label_check_2019.json
"""

import argparse
import collections
import json
import pathlib

import numpy as np
import xarray as xr

from fronts import line_labels
from fronts.data import csb

FRONT_TYPES = ("CF", "WF", "SF", "OF")
THREE_HOURS = np.timedelta64(3, "h")


def load_bulletins(raw_dir: pathlib.Path, years: list[int]) -> dict[np.datetime64, csb.Bulletin]:
    """Read every bulletin valid in ``years``. A reissued bulletin replaces the earlier one.

    Args:
        raw_dir: Folder of monthly downloads from ``fetch_csb.py``.
        years: Years to keep.

    Returns:
        Bulletins by valid time, in time order. Fronts with fewer than two points are dropped, and so are
        bulletins that do not parse.
    """
    bulletins, garbled = {}, 0
    for path in sorted(raw_dir.glob("*.txt")):
        for product in csb.split_products(path.read_text()):
            try:
                bulletin = csb.parse_bulletin(product)
            except ValueError:  # a few archived bulletins are cut short or have a mistyped point
                garbled += 1
                continue
            if bulletin.valid_time.astype(object).year in years:
                bulletin.fronts = [f for f in bulletin.fronts if len(f.lon) >= 2]
                bulletins[bulletin.valid_time] = bulletin
    print(f"Read {len(bulletins)} bulletins. Skipped {garbled} garbled ones in the archive.", flush=True)
    return dict(sorted(bulletins.items()))


def theta_e(temperature: np.ndarray, specific_humidity: np.ndarray, pressure_hpa: float) -> np.ndarray:
    """Return equivalent potential temperature (K) after Bolton (1980), equations 21, 22 and 38."""
    mixing_ratio = specific_humidity / (1 - specific_humidity)
    vapour_pressure = np.maximum(pressure_hpa * mixing_ratio / (0.622 + mixing_ratio), 1e-6)
    lifted_temperature = 2840.0 / (3.5 * np.log(temperature) - np.log(vapour_pressure) - 4.805) + 55.0
    dry = temperature * (1000.0 / pressure_hpa) ** (0.2854 * (1 - 0.28 * mixing_ratio))
    return dry * np.exp((3.376 / lifted_temperature - 0.00254) * mixing_ratio * 1e3 * (1 + 0.81 * mixing_ratio))


def front_length_km(front: csb.FrontLine) -> float:
    """Return the length of a front (km)."""
    lon = np.unwrap(front.lon, period=360.0)
    return float(line_labels.haversine_km(lon[:-1], front.lat[:-1], lon[1:], front.lat[1:]).sum())


def side_table(
    bulletins: dict[np.datetime64, csb.Bulletin], era5: xr.Dataset, offset_km: float, min_length_km: float
) -> dict[str, dict[str, float]]:
    """Measure, for each front type, which side of the point order is warm and which way the fronts move.

    Args:
        bulletins: Bulletins by valid time.
        era5: ERA5 fields on (time, level, latitude, longitude), from ``fetch_era5_wb2.py``.
        offset_km: How far either side of a front the temperature is sampled.
        min_length_km: Shorter fronts are left out.

    Returns:
        For each front type: the number of fronts, the share with warmer air on the left, the median
        contrast (K), the share that moved to the left in 3 hours, and the median motion (km).
    """
    lat, lon = era5["latitude"].values, era5["longitude"].values
    era5_times = set(era5["time"].values.astype("datetime64[m]"))
    contrast = collections.defaultdict(list)
    motion = collections.defaultdict(list)
    for time, bulletin in bulletins.items():
        fronts = [f for f in bulletin.fronts if f.front_type in FRONT_TYPES and front_length_km(f) >= min_length_km]
        if time in era5_times and fronts:
            fields = era5.sel(time=time, level=850)
            grid = theta_e(fields["temperature"].values, fields["specific_humidity"].values, 850.0)
            for front in fronts:
                contrast[front.front_type].append(line_labels.left_minus_right(grid, lat, lon, front, offset_km))
        later = bulletins.get(time + THREE_HOURS)
        if later is not None:
            for front in fronts:
                same_type = [f for f in later.fronts if f.front_type == front.front_type]
                motion[front.front_type].append(line_labels.leftward_motion_km(front, same_type, max_km=200.0))
    table = {}
    for front_type in FRONT_TYPES:
        c = np.array(contrast[front_type])
        m = np.array(motion[front_type])
        c, m = c[np.isfinite(c)], m[np.isfinite(m)]
        moving = m[np.abs(m) >= 10.0]  # a front that stays within the label precision has no direction
        table[front_type] = {
            "fronts_with_contrast": len(c),
            "warm_on_left_share": float((c > 0).mean()),
            "median_contrast_k": float(np.median(c)),
            "fronts_that_moved": len(moving),
            "moved_left_share": float((moving > 0).mean()),
            "median_motion_km": float(np.median(m)),
        }
    return table


def junction_table(bulletins: dict[np.datetime64, csb.Bulletin], radius_km: float) -> dict[str, object]:
    """Count the junctions and front ends of each kind.

    Args:
        bulletins: Bulletins by valid time.
        radius_km: How close two front ends must be to count as meeting.

    Returns:
        Mean counts per analysis of each junction kind, the share of occluded fronts with a cold and a warm
        front at one end, where each front type's ends are (free, joined to another end, on another front),
        and how often the joined end of a front is its first point.
    """
    kinds: collections.Counter[str] = collections.Counter()
    end_state = {t: collections.Counter() for t in FRONT_TYPES}
    first_point_joined = {t: [0, 0] for t in FRONT_TYPES}
    occluded, occluded_with_triple = 0, 0
    for bulletin in bulletins.values():
        fronts = bulletin.fronts
        junctions = line_labels.find_junctions(fronts, radius_km)
        triple_fronts = set()
        joined_ends: dict[int, list[int]] = collections.defaultdict(list)
        for junction in junctions:
            types = [fronts[i].front_type for i, _ in junction.ends]
            if len(junction.ends) > 1 or junction.through:
                kinds[line_labels.junction_kind(junction, fronts)] += 1
            if {"CF", "WF", "OF"} <= set(types):
                triple_fronts.update(i for i, _ in junction.ends)
            state = "joined" if len(junction.ends) > 1 else "on_front" if junction.through else "free"
            for i, end in junction.ends:
                if fronts[i].front_type in FRONT_TYPES:
                    end_state[fronts[i].front_type][state] += 1
                    if state == "joined":
                        joined_ends[i].append(end)
        for i, ends in joined_ends.items():
            if len(ends) == 1:  # only one end is joined, so the order of the points can be read
                first_point_joined[fronts[i].front_type][0] += ends[0] == 0
                first_point_joined[fronts[i].front_type][1] += 1
        occluded += sum(f.front_type == "OF" for f in fronts)
        occluded_with_triple += sum(fronts[i].front_type == "OF" for i in triple_fronts)
    n = len(bulletins)
    return {
        "junctions_per_analysis": {kind: round(count / n, 3) for kind, count in kinds.most_common(25)},
        "occluded_fronts_with_triple_point_share": occluded_with_triple / occluded,
        "end_state_share": {
            t: {state: count / sum(states.values()) for state, count in states.items()}
            for t, states in end_state.items()
        },
        "joined_end_is_first_point_share": {t: a / b for t, (a, b) in first_point_joined.items() if b},
    }


def size_table(bulletins: dict[np.datetime64, csb.Bulletin]) -> dict[str, float]:
    """Return how many lines and points one analysis holds, and how long the fronts are."""
    lines = np.array([len(b.fronts) for b in bulletins.values()])
    fronts = [f for b in bulletins.values() for f in b.fronts if f.front_type in FRONT_TYPES]
    points = np.array([len(f.lon) for f in fronts])
    lengths = np.array([front_length_km(f) for f in fronts])
    counts = collections.Counter(f.front_type for b in bulletins.values() for f in b.fronts)
    return {
        "analyses": len(bulletins),
        "lines_per_analysis_mean": float(lines.mean()),
        "lines_per_analysis_p99": float(np.percentile(lines, 99)),
        "lines_per_analysis_max": int(lines.max()),
        **{f"{t}_per_analysis_mean": counts[t] / len(bulletins) for t in (*FRONT_TYPES, "TROF")},
        "points_per_front_median": float(np.median(points)),
        "points_per_front_p99": float(np.percentile(points, 99)),
        "front_length_km_median": float(np.median(lengths)),
        "front_length_km_p99": float(np.percentile(lengths, 99)),
    }


def main() -> None:
    """Run the three checks and write the results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csb", type=pathlib.Path, required=True)
    parser.add_argument("--era5", type=pathlib.Path, required=True)
    parser.add_argument("--years", type=int, nargs="+", required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--offset_km", type=float, default=250.0)
    parser.add_argument("--min_length_km", type=float, default=300.0)
    parser.add_argument("--radius_km", type=float, default=50.0)
    args = parser.parse_args()
    bulletins = load_bulletins(args.csb, args.years)
    era5 = xr.concat([xr.open_zarr(args.era5 / f"{year}.zarr", chunks=None) for year in args.years], dim="time").load()
    result = {
        "settings": {k: v for k, v in vars(args).items() if k not in ("csb", "era5", "out")},
        "sizes": size_table(bulletins),
        "symbol_side": side_table(bulletins, era5, args.offset_km, args.min_length_km),
        "junctions": junction_table(bulletins, args.radius_km),
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
