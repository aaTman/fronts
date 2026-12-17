# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "scipy>=1.13", "xarray>=2024.9,<2025", "zarr>=2.18,<3"]
# ///
"""Check the vector labels FrontFinder trains on (NOAA PGEN XML, TWC GML) for what a line head needs.

For each folder of analyses it reports:

1. How many fronts carry a ``flipSide`` flag (XML only), and how many flags are true.
2. How often fronts move to the left of their point order by the next analysis. A high share for cold and
   warm fronts shows that the point order fixes the symbol side. Northern and southern fronts are counted
   apart.
3. How fronts meet (shared end points), and how many fronts and points one analysis holds.
4. For XML: whether each front has the same point order as in the WPC bulletin for the same time.

Usage:
    PYTHONPATH=src uv run scripts/spline_head/vector_label_check.py --xml labels/front_xmls \
        --gml labels/twc_fronts --csb data/csb_raw --out out/vector_label_check.json
"""

import argparse
import collections
import itertools
import json
import pathlib

import numpy as np
from label_check import (  # pyrefly: ignore[missing-import]
    FRONT_TYPES,
    front_length_km,
    junction_table,
    load_bulletins,
    size_table,
)

from fronts import line_labels
from fronts.data import csb, gml, pgen

GML_TYPES = {1: "CF", 2: "WF", 3: "SF", 4: "OF", 14: "TROF"}
Analyses = dict[np.datetime64, csb.Bulletin]


def read_xml_folder(folder: pathlib.Path) -> tuple[Analyses, dict[str, int]]:
    """Read every PGEN XML analysis in a folder.

    Args:
        folder: Folder of XML files.

    Returns:
        The analyses by valid time, and counts of fronts, fronts with a ``flipSide`` flag, flags that are
        true, and forming or dissipating fronts.
    """
    analyses, counts = {}, collections.Counter()
    for path in sorted(folder.glob("*.xml")):
        fronts = pgen.read_fronts(path)
        counts["fronts"] += len(fronts)
        counts["fronts_with_flip_flag"] += sum(f.flip_side is not None for f in fronts)
        counts["flip_flags_true"] += sum(bool(f.flip_side) for f in fronts)
        counts["forming_or_dissipating"] += sum(bool(f.stage) for f in fronts)
        time = pgen.valid_time(path.name).astype("datetime64[m]")
        analyses[time] = csb.Bulletin(time, [f.front for f in fronts], [], [])
    return dict(sorted(analyses.items())), dict(counts)


def read_gml_folder(folder: pathlib.Path) -> Analyses:
    """Read every TWC GML analysis under a folder, by valid time."""
    analyses = {}
    for path in sorted(folder.rglob("*.gml")):
        fronts, _ = gml.parse_fronts(path)
        time = gml.valid_time_from_path(path).astype("datetime64[m]")
        lines = [csb.FrontLine(GML_TYPES[code], lon, lat) for code, (lon, lat) in fronts if code in GML_TYPES]
        analyses[time] = csb.Bulletin(time, lines, [], [])
    return dict(sorted(analyses.items()))


def one_hemisphere(analyses: Analyses, south: bool) -> Analyses:
    """Keep only the fronts whose mean latitude is in one hemisphere."""
    return {
        time: csb.Bulletin(time, [f for f in a.fronts if (f.lat.mean() < 0) == south], [], [])
        for time, a in analyses.items()
    }


def motion_table(analyses: Analyses, min_length_km: float) -> dict[str, dict[str, float]]:
    """Measure how often fronts move to the left of their point order.

    Each front is compared with the fronts of its type in the next analysis, when that is 3 or 6 hours later.

    Args:
        analyses: Analyses by valid time, in time order.
        min_length_km: Shorter fronts are left out.

    Returns:
        For each front type: the number of fronts that moved, the share that moved to the left, and the
        median motion to the left (km per 3 hours).
    """
    motion = collections.defaultdict(list)
    for now, later in itertools.pairwise(analyses):
        hours = float((later - now) / np.timedelta64(1, "h"))
        if hours not in (3.0, 6.0):
            continue
        for front in analyses[now].fronts:
            if front.front_type in FRONT_TYPES and front_length_km(front) >= min_length_km:
                same_type = [f for f in analyses[later].fronts if f.front_type == front.front_type]
                moved = line_labels.leftward_motion_km(front, same_type, max_km=200.0 * hours / 3.0)
                motion[front.front_type].append(moved * 3.0 / hours)
    table = {}
    for front_type in FRONT_TYPES:
        m = np.array(motion[front_type])
        m = m[np.isfinite(m)]
        moving = m[np.abs(m) >= 10.0]  # a front that stays within the label precision has no direction
        if len(moving):
            table[front_type] = {
                "fronts_that_moved": len(moving),
                "moved_left_share": float((moving > 0).mean()),
                "median_motion_km_per_3h": float(np.median(m)),
            }
    return table


def order_against_bulletins(analyses: Analyses, bulletins: Analyses, match_km: float) -> dict[str, int]:
    """Compare the point order of XML fronts with the WPC bulletin fronts for the same times.

    Args:
        analyses: XML analyses by valid time.
        bulletins: WPC bulletins by valid time.
        match_km: How close the end points of two fronts must be to count as the same front.

    Returns:
        Counts of bulletin fronts found in the XML with the same order, with the reverse order, and not found.
    """
    counts: collections.Counter[str] = collections.Counter()
    for time, bulletin in bulletins.items():
        if time not in analyses:
            continue
        for front in bulletin.fronts:
            if front.front_type not in FRONT_TYPES:
                continue
            found = "not_found"
            for other in analyses[time].fronts:
                if other.front_type != front.front_type:
                    continue
                mine, theirs = [0, -1, 0, -1], [0, -1, -1, 0]
                ends = line_labels.haversine_km(front.lon[mine], front.lat[mine], other.lon[theirs], other.lat[theirs])
                if ends[:2].max() <= match_km:
                    found = "same_order"
                    break
                if ends[2:].max() <= match_km:
                    found = "reverse_order"
            counts[found] += 1
    return dict(counts)


def describe(analyses: Analyses, min_length_km: float, radius_km: float) -> dict[str, object]:
    """Return the size, motion and junction tables of a set of analyses."""
    return {
        "sizes": size_table(analyses),
        "motion": motion_table(analyses, min_length_km),
        "junctions": junction_table(analyses, radius_km),
    }


def main() -> None:
    """Run the checks and write the results as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--xml", type=pathlib.Path, required=True)
    parser.add_argument("--gml", type=pathlib.Path, required=True)
    parser.add_argument("--csb", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--min_length_km", type=float, default=300.0)
    parser.add_argument("--radius_km", type=float, default=50.0)
    args = parser.parse_args()
    xml, flags = read_xml_folder(args.xml)
    years = sorted({int(str(t)[:4]) for t in xml})
    bulletins = load_bulletins(args.csb, years)
    twc = read_gml_folder(args.gml)
    result = {
        "settings": {"min_length_km": args.min_length_km, "radius_km": args.radius_km},
        "xml": {
            "flags": flags,
            "order_against_bulletins": order_against_bulletins(xml, bulletins, match_km=15.0),
            **{
                str(year): describe(
                    {t: a for t, a in xml.items() if str(t)[:4] == str(year)}, args.min_length_km, args.radius_km
                )
                for year in years
            },
        },
        "gml": {
            "north": describe(one_hemisphere(twc, south=False), args.min_length_km, args.radius_km),
            "south": describe(one_hemisphere(twc, south=True), args.min_length_km, args.radius_km),
        },
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
