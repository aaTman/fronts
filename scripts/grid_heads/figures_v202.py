# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2", "scipy>=1.13", "xarray>=2024.9,<2025", "zarr>=2.18,<3", "matplotlib>=3.9", "cartopy>=0.23",
# ]
# ///
"""Draw maps of the v2.0.2 grid-head results: analyst, rule step on v2.0.2 bands, and the grid heads.

The cases are picked by a fixed rule, not by how well a method did: test analyses spread evenly through the year
that have an analyst triple point (cold, warm and occluded front meeting) inside the area.

Usage:
    PYTHONPATH=src uv run scripts/grid_heads/figures_v202.py --drawings out/v202_heads/drawings.pkl \
        --out out/v202_heads/figures
"""

import argparse
import pathlib
import pickle
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "spline_head"))
import figures  # pyrefly: ignore[missing-import]

from fronts import line_labels

PAPER = "#f1f0ea"
BOX = (228.0, 299.75, 25.0, 56.75)


def triple_points(fronts: list) -> list[tuple[float, float]]:
    """Return the (longitude, latitude) of each place where a cold, warm and occluded front end together."""
    found = []
    for junction in line_labels.find_junctions(fronts, radius_km=50.0):
        if line_labels.junction_kind(junction, fronts) == "CF+OF+WF":
            found.append((junction.lon % 360.0, junction.lat))
    return found


def main() -> None:
    """Write one overview figure and one zoomed figure."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--drawings", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--cases", type=int, default=4)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    saved = pickle.loads(args.drawings.read_bytes())
    figures.COLUMNS = (
        ("analyst", "Analyst (truth)"),
        ("bands_plus_rules", "Rule step on v2.0.2 bands"),
        ("grid_heads", "Grid heads + trace"),
    )
    with_triple = [i for i, fronts in enumerate(saved["analyst"]) if triple_points(fronts)]
    picks = [with_triple[k] for k in np.linspace(0, len(with_triple) - 1, args.cases).astype(int)]
    rows, zooms, marks = [], [], []
    for i in picks:
        truth = figures.scoring.Drawing(saved["analyst"][i], ["left"] * len(saved["analyst"][i]), [])
        drawings = {
            "analyst": truth,
            "bands_plus_rules": saved["bands_plus_rules"][i],
            "grid_heads": saved["grid_heads"][i],
        }
        title = str(saved["times"][i])[:13] + " UTC"
        lon, lat = triple_points(saved["analyst"][i])[0]
        rows.append((title, drawings, None, None, None))
        zooms.append((lon - 9.0, lon + 9.0, lat - 5.5, lat + 5.5))
        marks.append((lon, lat))
    figures.map_rows(args.out / "v202_cases_north.png", rows[:2], [BOX] * 2, size_km=140.0, facecolor=PAPER)
    figures.map_rows(args.out / "v202_cases_triple_points.png", rows, zooms, size_km=70.0, marks=marks, facecolor=PAPER)


if __name__ == "__main__":
    main()
