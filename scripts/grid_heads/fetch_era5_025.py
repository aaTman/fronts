# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "xarray>=2024.9,<2025",
#     "zarr>=2.18,<3",
#     "gcsfs>=2024.9",
#     "dask",
#     "numpy>=2",
#     "scipy>=1.13",
#     "scikit-image>=0.24",
#     "arraylake",
# ]
# ///
"""Read the 27 input channels of FrontFinder v2.0.2 for a few hundred times from WeatherBench2 ERA5 at 0.25 degrees.

The store is the public 13-level, 6-hourly copy of ERA5. The script reads the CONUS box, derives equivalent
potential temperature with ``fronts.data.derived`` (the code that made the training inputs), and writes one array
per split, channel last, in the order of ``fronts.grid_heads_v202.channel_names``. It is CPU and network work.

Usage:
    PYTHONPATH=src nice -n 19 uv run scripts/grid_heads/fetch_era5_025.py --times data/proto/times.npy \
        --out data/v202 --train 1500 --val 300 --test_stride 2 --workers 4
"""

import argparse
import concurrent.futures
import os
import pathlib
import time

import numpy as np
import xarray as xr

from fronts import grid_heads_v202 as gh
from fronts.data import derived

SOURCE = "gs://weatherbench2/datasets/era5/1959-2023_01_10-wb13-6h-1440x721.zarr"
BOX = {"latitude": slice(25.0, 56.75), "longitude": slice(228.0, 299.75)}
TRAIN_YEARS = [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2020, 2021]
VAL_YEAR, TEST_YEAR = 2022, 2019
source: xr.Dataset


def open_source() -> None:
    """Open the store in this process. Used as the worker initializer."""
    global source  # noqa: PLW0603
    os.nice(19)
    source = xr.open_zarr(SOURCE, chunks=None, storage_options={"token": "anon"}).sortby("latitude")


def channels(ds: xr.Dataset) -> np.ndarray:
    """Build the 27 channels from one time of the source variables, shape (latitude, longitude, channel)."""
    theta_e = derived.DERIVED_VARIABLE_REGISTRY["equivalent_potential_temperature"].compute(
        ds["temperature"], ds["specific_humidity"]
    )
    fields = {"equivalent_potential_temperature": theta_e, **{v: ds[v] for v in gh.LEVEL_VARIABLES[1:]}}
    pieces = [fields[v].sel(level=level).values for level in gh.LEVELS for v in gh.LEVEL_VARIABLES]
    pieces += [ds[v].values for v in gh.SINGLE_VARIABLES]
    return np.stack(pieces, axis=-1).astype(np.float32)


def read_time(job: tuple[int, np.datetime64]) -> tuple[int, np.ndarray]:
    """Read and derive the 27 channels at one time, shape (latitude, longitude, channel)."""
    index, when = job
    needed = ["temperature", "specific_humidity", *gh.LEVEL_VARIABLES[1:-1], *gh.SINGLE_VARIABLES]
    ds = source[needed].sel(time=when, level=list(gh.LEVELS)).sel(**BOX).load()
    return index, channels(ds)


def choose(times: np.ndarray, args: argparse.Namespace) -> dict[str, np.ndarray]:
    """Pick the times of each split: a random train subsample, evenly spaced validation times, strided test times."""
    years = times.astype("datetime64[Y]").astype(int) + 1970
    rng = np.random.default_rng(0)
    train = np.sort(rng.choice(np.flatnonzero(np.isin(years, TRAIN_YEARS)), args.train, replace=False))
    val_all = np.flatnonzero(years == VAL_YEAR)
    val = val_all[np.linspace(0, len(val_all) - 1, args.val).astype(int)]
    test = np.flatnonzero(years == TEST_YEAR)[:: args.test_stride]
    return {"train": times[train], "val": times[val], "test": times[test]}


def main() -> None:
    """Fetch every split to ``out/inputs_<split>.npy`` and ``out/times_<split>.npy``."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--times", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--train", type=int, default=1500)
    parser.add_argument("--val", type=int, default=300)
    parser.add_argument("--test_stride", type=int, default=2)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--limit", type=int, default=None, help="Read only this many times of each split (smoke test)")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    splits = choose(np.load(args.times).astype("datetime64[ns]"), args)
    start = time.time()
    with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=open_source) as pool:
        for name, split_times in splits.items():
            times = split_times[: args.limit]
            path = args.out / f"inputs_{name}.npy"
            if path.exists():
                continue
            np.save(args.out / f"times_{name}.npy", times)
            shape = (len(times), 128, 288, len(gh.channel_names()))
            out = np.lib.format.open_memmap(args.out / f"{name}.partial.npy", mode="w+", dtype=np.float32, shape=shape)
            for done, (index, x) in enumerate(pool.map(read_time, list(enumerate(times)), chunksize=2)):
                out[index] = x
                if done % 50 == 0:
                    print(f"{name} {done}/{len(times)} {time.time() - start:.0f}s", flush=True)
            out.flush()
            (args.out / f"{name}.partial.npy").rename(path)


if __name__ == "__main__":
    main()
