# /// script
# requires-python = ">=3.12"
# dependencies = ["numpy>=2", "scipy>=1.13", "xarray>=2024.9,<2025", "zarr>=2.18,<3", "scikit-image>=0.24"]
# ///
"""Give the rule-based spline step perfect input and score what it gets back.

The input is the analyst's own fronts, drawn as bands the way the training labels are made. So every miss
here is a limit of the spline step, not of the network. The spline step is ``splines.py`` from the
frontfinder-app repo (pass its folder as ``--splines_dir``). The scores are:

- line: how much of the analyst lines the drawn lines cover, and the reverse (within 50 km)
- type: how much of each analyst front type gets that type
- side: how much of each front type has its symbols on the analyst's side (left of the point order)
- junctions: how many places where three analyst fronts meet come back as three arms

Usage:
    PYTHONPATH=src uv run scripts/spline_head/oracle_vectorizer.py --csb data/csb_raw --era5 data/era5_wb2 \
        --splines_dir app_splines --year 2019 --out out/oracle_2019.json
"""

import argparse
import concurrent.futures
import json
import pathlib
import sys

import numpy as np
import scipy.ndimage
import xarray as xr
from label_check import load_bulletins, theta_e  # pyrefly: ignore[missing-import]

from fronts import line_labels
from fronts import line_scoring as scoring
from fronts.data import csb

TYPES = scoring.TYPES
GRID_LAT = np.arange(10.0, 85.01, 0.25)
GRID_LON = np.arange(170.0, 340.01, 0.25)
THREE_HOURS = np.timedelta64(3, "h")


def probabilities(fronts: list[csb.FrontLine], dilation: int, blur: float) -> xr.Dataset:
    """Draw analyst fronts as probability bands.

    Args:
        fronts: Fronts of one analysis.
        dilation: Cells each line is widened by on every side.
        blur: Standard deviation (cells) of a Gaussian blur over the bands, or 0 for none.

    Returns:
        One variable per front type, dims (latitude, longitude).
    """
    bands = line_labels.rasterize_bands(fronts, TYPES, GRID_LAT, GRID_LON, dilation)
    if blur:
        bands = scipy.ndimage.gaussian_filter(bands, sigma=(0, blur, blur))
    coords = {"latitude": GRID_LAT, "longitude": GRID_LON}
    return xr.Dataset({t: (("latitude", "longitude"), bands[k]) for k, t in enumerate(TYPES)}, coords=coords)


def drawing(boundaries: list) -> scoring.Drawing:
    """Turn the spline step's ``FrontBoundary`` objects into a drawing to score."""
    sections = [s for b in boundaries for line in b.lines for s in line]
    return scoring.Drawing(
        [csb.FrontLine(s.front_type, s.lon, s.lat) for s in sections],
        [s.symbol_side for s in sections],
        [
            (np.concatenate([s.lon for s in line]), np.concatenate([s.lat for s in line]))
            for b in boundaries
            for line in b.lines
        ],
    )


def run_time(job: tuple) -> scoring.Counts:
    """Draw and score one time. Runs in a worker process."""
    splines_dir, now, before, fields, threshold, dilation, blur, junction_radius_km = job
    sys.path.insert(0, splines_dir)
    import splines  # pyrefly: ignore[missing-import]

    config = splines.SplineConfig(threshold=threshold)
    analyst = [f for f in now.fronts if f.front_type in TYPES]
    previous = None
    if before is not None:
        earlier = [f for f in before.fronts if f.front_type in TYPES]
        previous = splines.extract_fronts(probabilities(earlier, dilation, blur), config)
    drawn = splines.extract_fronts(probabilities(analyst, dilation, blur), config, *fields, previous=previous)
    return scoring.score(analyst, drawing(drawn), junction_radius_km=junction_radius_km)


def main() -> None:
    """Score a year of analyses and write the totals as JSON."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csb", type=pathlib.Path, required=True)
    parser.add_argument("--era5", type=pathlib.Path, required=True)
    parser.add_argument("--splines_dir", required=True)
    parser.add_argument("--year", type=int, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--step", type=int, default=1, help="Use every n-th 6-hourly analysis")
    parser.add_argument("--threshold", type=float, default=0.25)
    parser.add_argument("--dilation", type=int, default=1)
    parser.add_argument("--blur", type=float, default=0.0)
    parser.add_argument("--junction_radius_km", type=float, default=75.0)
    parser.add_argument("--workers", type=int, default=12)
    args = parser.parse_args()
    bulletins = load_bulletins(args.csb, [args.year])
    era5 = xr.open_zarr(args.era5 / f"{args.year}.zarr", chunks=None).sel(level=850).load()
    jobs = []
    for time in era5["time"].values.astype("datetime64[m]")[:: args.step]:
        if time not in bulletins:
            continue
        at = era5.sel(time=time)
        temperature = at["temperature"].copy(
            data=theta_e(at["temperature"].values, at["specific_humidity"].values, 850.0)
        )
        fields = (temperature, at["u_component_of_wind"], at["v_component_of_wind"])
        before = bulletins.get(time - THREE_HOURS)
        jobs.append(
            (
                args.splines_dir,
                bulletins[time],
                before,
                fields,
                args.threshold,
                args.dilation,
                args.blur,
                args.junction_radius_km,
            )
        )
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        totals = scoring.total(pool.map(run_time, jobs, chunksize=4))
    result = {
        "settings": {k: v for k, v in vars(args).items() if k not in ("csb", "era5", "out", "splines_dir", "workers")},
        "analyses": len(jobs),
        "scores": scoring.ratios(totals),
        "counts": {k: round(float(v), 1) for k, v in sorted(totals.items())},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
