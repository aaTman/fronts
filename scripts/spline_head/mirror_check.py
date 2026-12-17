# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "torch==2.13.0",
#     "numpy>=2",
#     "scipy>=1.13",
#     "xarray>=2024.9,<2025",
#     "zarr>=2.18,<3",
#     "gcsfs>=2024.6",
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
"""Test the mirror rule for Southern Hemisphere fronts with the prototype line decoder.

The prototype was trained on Northern Hemisphere fronts only. A Southern Hemisphere weather state, mirrored at
the equator (latitudes flipped, northward wind negated), looks like a northern one. This script runs the
northern network on mirrored southern fields and mirrors the decoded lines back. Mirroring a line flips the
side its symbols are on, so the point order of each line is reversed as well.

The lines are scored against the TWC global analysis in both hemispheres. The northern score is the reference:
it shows how well the network matches TWC analysts where it was trained.

Usage (run the two stages in order):
    PYTHONPATH=src uv run scripts/spline_head/mirror_check.py fetch --era5 data/era5_2024.zarr
    PYTHONPATH=src uv run scripts/spline_head/mirror_check.py score --era5 data/era5_2024.zarr \
        --gml labels/twc_fronts --model out/proto --splines_dir app_splines --out out/mirror_check.json
"""

import argparse
import concurrent.futures
import json
import pathlib
import pickle

import numpy as np
import scipy.ndimage
import xarray as xr
from prototype import (  # pyrefly: ignore[missing-import]
    LAT,
    LON,
    SURFACE,
    THETA_E_850,
    U_850,
    V_850,
    decoded_drawing,
    input_channels,
    joined_drawing,
    load_model,
    predict,
    rule_drawing,
    score_all,
)

from fronts.data import csb, gml

SOURCE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
LEVEL_VARIABLES = ["temperature", "specific_humidity", "u_component_of_wind", "v_component_of_wind"]
NORTHWARD_WINDS = ["v_component_of_wind", "10m_v_component_of_wind"]
LEVELS = [1000, 925, 850]
GML_TYPES = {1: "CF", 2: "WF", 3: "SF", 4: "OF"}
TIMES = np.arange(np.datetime64("2024-01-01T00"), np.datetime64("2024-02-08T00"), np.timedelta64(12, "h"))


def coarsen(field: np.ndarray) -> np.ndarray:
    """Average a global 0.25 degree field onto the 1.5 degree grid, as a conservative regridding does.

    Args:
        field: Values with dims (..., latitude, longitude) on the 0.25 degree grid (721 by 1440).

    Returns:
        Values on the 1.5 degree grid (121 by 240). Each one is the mean over a 1.5 degree cell.
    """
    weights = np.array([0.5, 1, 1, 1, 1, 1, 0.5]) / 6.0
    field = scipy.ndimage.convolve1d(field, weights, axis=-2, mode="nearest")
    return scipy.ndimage.convolve1d(field, weights, axis=-1, mode="wrap")[..., ::6, ::6]


def fetch_time(job: tuple[xr.Dataset, np.datetime64]) -> xr.Dataset:
    """Read one time of the 0.25 degree fields and coarsen it to 1.5 degrees."""
    source, time = job
    fine = source[LEVEL_VARIABLES + SURFACE].sel(time=time, level=LEVELS).load()
    coords = {"level": LEVELS, "latitude": fine["latitude"].values[::6], "longitude": fine["longitude"].values[::6]}
    coarse = {
        name: (fine[name].dims, coarsen(fine[name].values.astype(np.float64)).astype(np.float32)) for name in fine
    }
    return xr.Dataset(coarse, coords=coords).expand_dims(time=[time])


def fetch(args: argparse.Namespace) -> None:
    """Write ERA5 at 1.5 degrees, global, every 12 hours of the label sample period."""
    source = xr.open_zarr(SOURCE, chunks=None, storage_options={"token": "anon"})
    with concurrent.futures.ThreadPoolExecutor(8) as pool:
        parts = list(pool.map(fetch_time, [(source, t) for t in TIMES.astype("datetime64[ns]")]))
    xr.concat(parts, dim="time").sortby("latitude").to_zarr(args.era5, mode="w")
    print(f"{len(parts)} times written", flush=True)


def model_area(ds: xr.Dataset, south: bool) -> xr.Dataset:
    """Cut the fields to the model area. For the south, mirror them at the equator.

    Args:
        ds: Global fields on (time, level, latitude, longitude) at 1.5 degrees.
        south: Take the southern area and mirror it, so it reads like a northern one.

    Returns:
        Fields on the model's latitudes and longitudes. In the mirrored fields the northward winds are
        negated and the latitudes are the positive ones.
    """
    area = ds.sel(latitude=-LAT if south else LAT, longitude=LON, method="nearest", tolerance=0.01)
    if south:
        area = area.assign_coords(latitude=LAT)
        for name in NORTHWARD_WINDS:
            area[name] = -area[name]
    return area.transpose("time", "level", "latitude", "longitude")


def mirrored(front: csb.FrontLine, reverse: bool = True) -> csb.FrontLine:
    """Mirror a front at the equator. Reversing the point order keeps its symbols on the left."""
    order = slice(None, None, -1) if reverse else slice(None)
    return csb.FrontLine(front.front_type, front.lon[order], -front.lat[order])


def inside_parts(front: csb.FrontLine) -> list[csb.FrontLine]:
    """Return the stretches of a front that lie inside the model area, each with at least two points."""
    lon = front.lon % 360.0
    inside = (front.lat >= LAT[0]) & (front.lat <= LAT[-1]) & (lon >= LON[0]) & (lon <= LON[-1])
    edges = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(int)))
    return [
        csb.FrontLine(front.front_type, lon[a:b], front.lat[a:b])
        for a, b in zip(edges[::2], edges[1::2], strict=True)
        if b - a >= 2
    ]


def analyst_fronts(folder: pathlib.Path, time: np.datetime64, south: bool, reverse: bool) -> list[csb.FrontLine]:
    """Read the TWC fronts of one time inside the model area. Southern fronts are mirrored to the north."""
    stamp = str(time.astype("datetime64[s]")).replace("-", "").replace(":", "")
    path = next((folder / stamp[:8] / stamp[9:11]).glob(f"*{stamp}Z*.gml"))
    parsed, _ = gml.parse_fronts(path)
    fronts = [csb.FrontLine(GML_TYPES[code], lon, lat) for code, (lon, lat) in parsed if code in GML_TYPES]
    if south:
        fronts = [mirrored(f, reverse) for f in fronts]
    return [part for f in fronts for part in inside_parts(f)]


def score(args: argparse.Namespace) -> None:
    """Score the network against the TWC analysis in the north, and in the mirrored south.

    Both outputs of the network are scored: the line decoder, and the band head followed by the rule-based
    spline step. The times are 12 hours apart, so the rules get no earlier lines and use no motion.
    """
    ds = xr.open_zarr(args.era5, chunks=None).load()
    times = ds["time"].values
    model, saved = load_model(args.model)
    tuning = json.loads((args.model / "metrics.json").read_text())["threshold_tuning_line_f1"]
    thresholds = {method: float(max(scores, key=lambda t: scores[t])) for method, scores in tuning.items()}
    result: dict[str, object] = {"analyses": len(times), "thresholds": thresholds}
    kept: dict[str, object] = {"times": times}
    for name, south in (("north", False), ("south_mirrored", True)):
        raw = input_channels(model_area(ds, south))
        bands, logits, points = predict(model, saved, raw, None, np.arange(len(raw)))
        decoded = [decoded_drawing(lg, pt, thresholds["decoder"]) for lg, pt in zip(logits, points, strict=True)]
        fields = [(raw[k, THETA_E_850], raw[k, U_850], raw[k, V_850]) for k in range(len(raw))]
        jobs = [(args.splines_dir, bands[k], None, fields[k], thresholds["rules"]) for k in range(len(raw))]
        with concurrent.futures.ProcessPoolExecutor(8) as pool:
            ruled = list(pool.map(rule_drawing, jobs, chunksize=4))
        drawings = {
            "line_decoder": ([joined_drawing(d, 100.0) for d in decoded], 25.0),
            "bands_plus_rules": (ruled, 25.0),
        }
        analyst = [analyst_fronts(args.gml, t, south, reverse=True) for t in times]
        result[name] = {method: score_all(analyst, drawn, join_km) for method, (drawn, join_km) in drawings.items()}
        kept[name] = {"analyst": analyst, **{method: drawn for method, (drawn, _) in drawings.items()}}
        if south:
            wrong = [analyst_fronts(args.gml, t, south, reverse=False) for t in times]
            result["south_mirrored_without_order_reversal"] = {
                method: {k: v for k, v in score_all(wrong, drawn, join_km).items() if k.startswith("side")}
                for method, (drawn, join_km) in drawings.items()
            }
    args.out.write_text(json.dumps(result, indent=2))
    args.out.with_suffix(".pkl").write_bytes(pickle.dumps(kept))  # the drawings, in the northern form, for figures
    print(json.dumps(result, indent=2))


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["fetch", "score"])
    parser.add_argument("--era5", type=pathlib.Path, required=True)
    parser.add_argument("--gml", type=pathlib.Path)
    parser.add_argument("--model", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--splines_dir", help="Folder with splines.py from frontfinder-app")
    args = parser.parse_args()
    {"fetch": fetch, "score": score}[args.stage](args)


if __name__ == "__main__":
    main()
