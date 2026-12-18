"""Score the grid heads on the Southern Hemisphere by mirroring it onto the CONUS grid.

The heads and v2.0.2 saw northern fronts only. A southern weather state, mirrored at the equator (latitude flipped,
northward wind negated), looks like a northern one. The script runs the model on mirrored southern fields, then
mirrors the analyst fronts the same way and scores both hemispheres against the TWC global analysis. The north is
the reference. Reversing a mirrored line keeps its symbols on the same side.

Stages: ``fetch`` reads 0.25 degree ERA5 for both boxes (ARCO store, 2024-01-01 to 2024-02-07, every 12 hours) and
``score`` runs the model and writes ``mirror_metrics.json`` and ``mirror_drawings.pkl`` in the config's ``out_dir``.

Usage (from ``~/fronts-spline-head``):
    scripts/grid_heads/mirror_v202.py fetch --config CONFIG --gml labels/twc_fronts
    scripts/grid_heads/mirror_v202.py score --config CONFIG --gml labels/twc_fronts
"""

import argparse
import json
import pathlib
import pickle

import fetch_era5_025 as era5
import grid_heads_v202 as s
import numpy as np
import xarray as xr
import yaml

from fronts import grid_heads_v202 as gh
from fronts.data import csb, gml

SOURCE = "gs://gcp-public-data-arco-era5/ar/full_37-1h-0p25deg-chunk-1.zarr-v3"
TIMES = np.arange(np.datetime64("2024-01-01T00"), np.datetime64("2024-02-08T00"), np.timedelta64(12, "h"))
GML_TYPES = {1: "CF", 2: "WF", 3: "SF", 4: "OF"}
NORTHWARD = [gh.channel_index("v_component_of_wind", level) for level in gh.LEVELS] + [
    gh.channel_names().index("10m_v_component_of_wind")
]


def fetch(cfg: dict, args: argparse.Namespace) -> None:
    """Read the 27 channels of the northern box and the southern box at every time."""
    out = pathlib.Path(cfg["out_dir"])
    lat, lon = s.grid(cfg)
    source = xr.open_zarr(SOURCE, chunks=None, storage_options={"token": "anon"}).sortby("latitude")
    needed = ["temperature", "specific_humidity", *gh.LEVEL_VARIABLES[1:-1], *gh.SINGLE_VARIABLES]
    boxes = {"north": (lat[0], lat[-1]), "south": (-lat[-1], -lat[0])}
    arrays = {name: [] for name in boxes}
    for when in TIMES.astype("datetime64[ns]"):
        full = source[needed].sel(time=when, level=list(gh.LEVELS)).sel(longitude=slice(lon[0], lon[-1]))
        for name, (low, high) in boxes.items():
            arrays[name].append(era5.channels(full.sel(latitude=slice(low, high)).load()))
    for name, rows in arrays.items():
        np.save(out / f"mirror_inputs_{name}.npy", np.stack(rows))
    np.save(out / "mirror_times.npy", TIMES)


def mirrored(front: csb.FrontLine) -> csb.FrontLine:
    """Mirror a front at the equator. Reversing the point order keeps its symbols on the same side."""
    return csb.FrontLine(front.front_type, front.lon[::-1], -front.lat[::-1])


def analyst_fronts(
    folder: pathlib.Path, time: np.datetime64, south: bool, lat: np.ndarray, lon: np.ndarray
) -> list[csb.FrontLine]:
    """Read the TWC fronts of one time and keep the stretches inside the grid. Southern fronts are mirrored first."""
    stamp = str(time.astype("datetime64[s]")).replace("-", "").replace(":", "")
    path = next((folder / stamp[:8] / stamp[9:11]).glob(f"*{stamp}Z*.gml"))
    parsed, _ = gml.parse_fronts(path)
    fronts = [csb.FrontLine(GML_TYPES[code], x, y) for code, (x, y) in parsed if code in GML_TYPES]
    if south:
        fronts = [mirrored(f) for f in fronts]
    parts = []
    for front in fronts:
        x = front.lon % 360.0
        inside = (front.lat >= lat[0]) & (front.lat <= lat[-1]) & (x >= lon[0]) & (x <= lon[-1])
        edges = np.flatnonzero(np.diff(np.concatenate([[False], inside, [False]]).astype(int)))
        parts += [
            csb.FrontLine(front.front_type, x[a:b], front.lat[a:b])
            for a, b in zip(edges[::2], edges[1::2], strict=True)
            if b - a >= 2
        ]
    return parts


def score(cfg: dict, args: argparse.Namespace) -> None:
    """Score the heads and the rule step in the north and in the mirrored south."""
    out = pathlib.Path(cfg["out_dir"])
    lat, lon = s.grid(cfg)
    times = np.load(out / "mirror_times.npy")
    thresholds = json.loads((out / "metrics.json").read_text())["thresholds"]
    full, trainable = gh.build_model(cfg["model_path"])
    trainable.load_weights(out / "heads.weights.h5")
    result: dict[str, object] = {"analyses": len(times), "thresholds": thresholds}
    kept: dict[str, object] = {"times": times}
    for name in ("north", "south"):
        x = np.load(out / f"mirror_inputs_{name}.npy")
        if name == "south":
            x = x[:, ::-1].copy()
            x[..., NORTHWARD] *= -1
        outs = s.predict(full, lambda t, x=x: x[np.searchsorted(times, t)], times, cfg["batch_size"])
        drawings = {
            "grid_heads": s.trace_drawings(
                outs, lat, lon, thresholds["centre"], thresholds["junction"], cfg.get("min_cells", 4)
            ),
            "bands_plus_rules": s.rule_drawings(cfg["splines_dir"], outs, lat, lon, thresholds["rules"], args.workers),
        }
        analyst = [analyst_fronts(args.gml, t, name == "south", lat, lon) for t in times]
        result[name] = {
            f"{m:.0f}_{j:.0f}": {k: gh.summarize(analyst, d, 25.0, m, j) for k, d in drawings.items()}
            for m, j in s.DISTANCES
        }
        kept[name] = {"analyst": analyst, **drawings}
    (out / "mirror_metrics.json").write_text(json.dumps(result, indent=2))
    (out / "mirror_drawings.pkl").write_bytes(pickle.dumps(kept))
    print(json.dumps(result, indent=2))


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["fetch", "score"])
    parser.add_argument("--config", type=pathlib.Path, required=True)
    parser.add_argument("--gml", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()
    {"fetch": fetch, "score": score}[args.stage](yaml.safe_load(args.config.read_text()), args)


if __name__ == "__main__":
    main()
