# /// script
# requires-python = ">=3.12"
# dependencies = ["xarray>=2024.9,<2025", "zarr>=2.18,<3", "gcsfs>=2024.9", "dask>=2024.9", "numpy>=2"]
# ///
"""Copy a small ERA5 subset from the public WeatherBench2 store to a local zarr store, one store per year.

The source is ERA5 at 1.5 degrees and 6 hours. The copy keeps the area of the WPC surface analysis, five
pressure levels and four surface fields. It is write-once data read one map at a time, so it is zarr with
small time chunks.

Usage:
    uv run scripts/spline_head/fetch_era5_wb2.py --out data/era5_wb2 --start 2011 --end 2022
"""

import argparse
import pathlib
import shutil

import xarray as xr

SOURCE = "gs://weatherbench2/datasets/era5/1959-2023_01_10-6h-240x121_equiangular_with_poles_conservative.zarr"
LEVEL_VARIABLES = ["temperature", "specific_humidity", "u_component_of_wind", "v_component_of_wind"]
SURFACE_VARIABLES = ["mean_sea_level_pressure", "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
LEVELS = [1000, 925, 850, 700, 500]


def subset(source: xr.Dataset, year: int) -> xr.Dataset:
    """Select one year of the fields and the area the label check needs.

    Args:
        source: The WeatherBench2 dataset, dims (time, level, longitude, latitude).
        year: Year to keep.

    Returns:
        Dataset with dims (time, level, latitude, longitude), latitudes 0 to 90 and longitudes 150 to 358.5.
    """
    ds = source[LEVEL_VARIABLES + SURFACE_VARIABLES].sel(
        time=str(year), level=LEVELS, latitude=slice(0, 90), longitude=slice(150, 360)
    )
    return ds.transpose("time", "level", "latitude", "longitude")


def main() -> None:
    """Write each year that is not on disk yet."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--end", type=int, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    source = xr.open_zarr(SOURCE, storage_options={"token": "anon"}, chunks={})
    for year in range(args.start, args.end + 1):
        path = args.out / f"{year}.zarr"
        if path.exists():
            continue
        partial = args.out / f"{year}.partial.zarr"
        shutil.rmtree(partial, ignore_errors=True)
        ds = subset(source, year).chunk({"time": 16, "level": -1, "latitude": -1, "longitude": -1})
        for name in ds.variables:
            ds[name].encoding.pop("chunks", None)
        ds.to_zarr(partial, mode="w")
        partial.rename(path)
        print(f"{year}: {ds.sizes['time']} times written", flush=True)


if __name__ == "__main__":
    main()
