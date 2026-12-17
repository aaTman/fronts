# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "torch==2.13.0",
#     "numpy>=2",
#     "scipy>=1.13",
#     "xarray>=2024.9,<2025",
#     "zarr>=2.18,<3",
#     "scikit-image>=0.24",
#     "matplotlib>=3.9",
# ]
#
# [[tool.uv.index]]
# name = "pytorch-cu130"
# url = "https://download.pytorch.org/whl/cu130"
# explicit = true
#
# [tool.uv.sources]
# torch = { index = "pytorch-cu130" }
# ///
"""Trace the true targets of the test year to find the ceiling of the rule step on this grid.

If the tracer scores low on perfect centerline, junction and arrow maps, the loss is in the tracer and not in the
heads. Usage: PYTHONPATH=src uv run scripts/grid_heads/oracle_trace.py --csb data/csb_raw --work data/proto \
    --targets data/grid_heads --limit 300
"""

import argparse
import json
import pathlib
import sys

import numpy as np

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from grid_heads import FINE_LAT, FINE_LON, TEST_YEAR, analyst_fronts, load_bulletins, score_all

from fronts import grid_trace

ARROW_SCALE = 127


def main() -> None:
    """Trace true targets with several tracer settings and print the scores."""
    parser = argparse.ArgumentParser()
    parser.add_argument("--csb", type=pathlib.Path, required=True)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--targets", type=pathlib.Path, required=True)
    parser.add_argument("--limit", type=int, default=300)
    args = parser.parse_args()
    times = np.load(args.work / "times.npy")
    index = np.flatnonzero(times.astype("datetime64[Y]").astype(int) + 1970 == TEST_YEAR)[: args.limit]
    bulletins = load_bulletins(args.csb, [TEST_YEAR])
    analyst = [analyst_fronts(bulletins[t]) for t in times[index].astype("datetime64[m]")]
    centre = np.load(args.targets / "centre.npy", mmap_mode="r")
    junctions = np.load(args.targets / "junctions.npy", mmap_mode="r")
    arrows = np.load(args.targets / "arrows.npy", mmap_mode="r")
    bands = np.load(args.work / "bands.npy", mmap_mode="r")
    result = {}
    for min_cells in (4, 2, 1):
        for use_junctions in (True, False):
            drawn = [
                grid_trace.trace(
                    np.asarray(centre[i], dtype=float),
                    np.asarray(junctions[i], dtype=float) if use_junctions else np.zeros((3, *centre.shape[1:])),
                    np.asarray(arrows[i], dtype=float) / ARROW_SCALE,
                    np.asarray(bands[i], dtype=float),
                    FINE_LAT,
                    FINE_LON,
                    min_cells=min_cells,
                )
                for i in index
            ]
            s = score_all(analyst, drawn, 25.0)
            result[f"min_cells={min_cells} junctions={use_junctions}"] = {
                k: s[k] for k in ("line_f1", "line_recall", "line_precision", "triple_point", "sections_per_analysis")
            }
    print(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
