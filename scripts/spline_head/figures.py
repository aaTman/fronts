# /// script
# requires-python = ">=3.12"
# dependencies = [
#     "numpy>=2", "scipy>=1.13", "xarray>=2024.9,<2025", "zarr>=2.18,<3", "matplotlib>=3.9", "cartopy>=0.23",
# ]
# ///
"""Draw the figures of the spline-head report from the saved prototype results.

Maps show the analyst's fronts, the band head plus the rule-based spline step, and the line decoder, with the
usual front symbols on the side each method gives. Bar charts show the scores.

Usage:
    PYTHONPATH=src uv run scripts/spline_head/figures.py --work data/proto --results out --era5 data/era5_2024.zarr \
        --out out/figures
"""

import argparse
import functools
import json
import pathlib
import pickle

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import xarray as xr
from cartopy import feature  # pyrefly: ignore[missing-import]

from fronts import line_labels
from fronts import line_scoring as scoring
from fronts.data import csb

LAT = np.arange(15.0, 82.6, 1.5)
LON = np.arange(172.5, 337.6, 1.5)
MSLP_CHANNEL = 11
KM_PER_DEGREE = 111.2
COLD, WARM, OCCLUDED = "#1f5fd0", "#d62f2f", "#7b3fc4"
INK, MUTED, GRID = "#191919", "#666666", "#e6e6e6"
LAND, COAST = "#f1eee6", "#8c8c8c"
SERIES = ["#257de0", "#f47230", "#00b894"]
COLUMNS = (("analyst", "Analyst (truth)"), ("bands_plus_rules", "Band head + rules"), ("line_decoder", "Line decoder"))


def to_plot(lon: np.ndarray) -> np.ndarray:
    """Return longitudes in 0 to 360, which is unbroken across the model area."""
    return lon % 360.0


def symbol(base: np.ndarray, tangent: np.ndarray, normal: np.ndarray, round_one: bool, size_km: float) -> np.ndarray:
    """Return the outline of one front symbol, a triangle or a half circle, as (longitude, latitude) points."""
    if round_one:
        angles = np.linspace(0.0, np.pi, 13)
        offsets = size_km * (np.cos(angles)[:, None] * tangent + np.sin(angles)[:, None] * normal)
    else:
        offsets = size_km * np.array([-tangent, 1.4 * normal, tangent])
    scale = KM_PER_DEGREE * np.array([np.cos(np.radians(base[1])), 1.0])
    return base + offsets / scale


def draw_front(ax: plt.Axes, front: csb.FrontLine, side: str, size_km: float) -> None:
    """Draw one front with its symbols.

    Cold fronts get triangles and warm fronts half circles, on the given side of the point order. Occluded
    fronts get both on that side. Stationary fronts get triangles on that side and half circles on the other.
    """
    kind = front.front_type
    lon, lat = line_labels.resample(front.lon, front.lat, 25.0)
    lon = to_plot(lon)
    if kind == "SF":
        ax.plot(lon, lat, color=COLD, linewidth=1.6, zorder=3)
        ax.plot(lon, lat, color=WARM, linewidth=1.6, zorder=3, dashes=(4, 4))
    else:
        ax.plot(lon, lat, color={"CF": COLD, "WF": WARM, "OF": OCCLUDED}[kind], linewidth=1.6, zorder=3)
    step = max(round(4.0 * size_km / 25.0), 1)
    east, north = line_labels.left_normals(lon, lat)
    sign = 1.0 if side == "left" else -1.0
    for count, k in enumerate(range(step // 2, len(lon) - 1, step)):
        normal = sign * np.array([east[k], north[k]])
        tangent = np.array([normal[1], -normal[0]])
        round_one = kind == "WF" or (kind in ("OF", "SF") and count % 2 == 1)
        if kind == "SF" and round_one:
            normal = -normal
        color = OCCLUDED if kind == "OF" else WARM if round_one else COLD
        outline = symbol(np.array([lon[k], lat[k]]), tangent, normal, round_one, size_km)
        ax.fill(outline[:, 0], outline[:, 1], color=color, linewidth=0, zorder=4)


@functools.cache
def map_lines(category: str, name: str) -> list[np.ndarray]:
    """Return the lines of a Natural Earth 50m layer as (longitude, latitude) arrays. Polygons give their rings."""
    lines = []
    for shape in feature.NaturalEarthFeature(category, name, "50m").geometries():
        for part in getattr(shape, "geoms", [shape]):
            rings = [part.exterior, *part.interiors] if part.geom_type == "Polygon" else [part]
            lines += [np.asarray(ring.coords)[:, :2] for ring in rings]
    return lines


def draw_land(ax: plt.Axes) -> None:
    """Draw land, coastlines, country borders, and state lines under the fronts.

    The maps use longitudes of 0 to 360, so every shape is drawn twice: as stored and shifted by 360 degrees.
    """
    layers = (
        ("physical", "land", None, 0.0),
        ("physical", "coastline", COAST, 0.6),
        ("cultural", "admin_0_boundary_lines_land", COAST, 0.5),
        ("cultural", "admin_1_states_provinces_lines", "#b5b5b5", 0.3),
    )
    for category, name, color, width in layers:
        for line in map_lines(category, name):
            for shift in (0.0, 360.0):
                if color is None:
                    ax.fill(line[:, 0] + shift, line[:, 1], color=LAND, linewidth=0, zorder=0)
                else:
                    ax.plot(line[:, 0] + shift, line[:, 1], color=color, linewidth=width, zorder=1)


def mirrored_back(drawing: scoring.Drawing) -> scoring.Drawing:
    """Mirror a drawing from the northern form back to the south. The point order is reversed again."""
    sections = [csb.FrontLine(f.front_type, f.lon[::-1], -f.lat[::-1]) for f in drawing.sections]
    return scoring.Drawing(sections, drawing.sides, [])


def map_rows(
    path: pathlib.Path,
    rows: list[tuple[str, dict[str, scoring.Drawing], np.ndarray, np.ndarray, np.ndarray]],
    extents: list[tuple[float, float, float, float]],
    size_km: float,
    marks: list[tuple[float, float]] | None = None,
    facecolor: str = "white",
) -> None:
    """Draw one row of three maps for each case: analyst, band head plus rules, line decoder.

    Args:
        path: PNG file to write.
        rows: For each case: a title, the drawing of each method, and the sea level pressure (Pa) with its
            latitudes and longitudes.
        extents: (west, east, south, north) of each row.
        size_km: Size of the front symbols.
        marks: For each row, an optional (longitude, latitude) to circle, such as an analyst triple point.
        facecolor: Background color of the figure. A row with no sea level pressure (None) draws no contours.
    """
    shapes = [(n - s) / ((e - w) * np.cos(np.radians((s + n) / 2.0))) for w, e, s, n in extents]
    fig, axes = plt.subplots(
        len(rows), 3, figsize=(16.5, sum(5.0 * shape + 0.75 for shape in shapes) + 0.5), squeeze=False
    )
    for r, (title, drawings, mslp, lat, lon) in enumerate(rows):
        west, east, south, north = extents[r]
        for c, (key, name) in enumerate(COLUMNS):
            ax = axes[r, c]
            draw_land(ax)
            if mslp is not None:
                ax.contour(lon, lat, mslp / 100.0, levels=np.arange(940, 1064, 8), colors="#b9c4d4", linewidths=0.5)
            for front, side in zip(drawings[key].sections, drawings[key].sides, strict=True):
                draw_front(ax, front, side, size_km)
            if marks:
                ax.plot(*marks[r], marker="o", markersize=26, markerfacecolor="none", markeredgecolor=INK, zorder=5)
            ax.set_xlim(west, east)
            ax.set_ylim(south, north)
            ax.set_aspect(1.0 / np.cos(np.radians((south + north) / 2.0)))
            ax.set_title(f"{name}  ({title})", fontsize=10, color=INK, loc="left")
            ax.tick_params(labelsize=8, colors=MUTED, length=0)
            for spine in ax.spines.values():
                spine.set_color(GRID)
    keys = [
        plt.Line2D([], [], color=COLD, linewidth=2, marker="^", markersize=8),
        plt.Line2D([], [], color=WARM, linewidth=2, marker="o", markersize=8),
        plt.Line2D([], [], color=OCCLUDED, linewidth=2, marker="^", markersize=8),
        plt.Line2D([], [], color=WARM, gapcolor=COLD, linewidth=2, dashes=(2.5, 2.5)),
        plt.Line2D([], [], color="#b9c4d4", linewidth=1),
    ]
    names = [
        "Cold front (triangles)",
        "Warm front (half circles)",
        "Occluded front (both, same side)",
        "Stationary front (both, opposite sides)",
        "Sea level pressure, every 8 hPa",
    ]
    if all(row[2] is None for row in rows):
        keys, names = keys[:-1], names[:-1]
    fig.legend(
        keys,
        names,
        loc="lower center",
        ncol=len(keys),
        frameon=False,
        fontsize=10,
        handlelength=3.0,
    )
    fig.tight_layout(rect=(0, 0.5 / fig.get_figheight(), 1, 1))
    fig.savefig(path, dpi=120, facecolor=facecolor)
    plt.close(fig)


def bar_panels(path: pathlib.Path, panels: list[tuple[str, list[str], dict[str, list[float]]]], note: str) -> None:
    """Draw small bar charts side by side. Every bar is a share from 0 to 100%.

    Args:
        path: PNG file to write.
        panels: For each panel: a title, the group labels, and the values (0 to 1) of each series by name.
        note: One line under the charts.
    """
    fig, axes = plt.subplots(1, len(panels), figsize=(4.6 * len(panels), 3.9), squeeze=False)
    for ax, (title, groups, series) in zip(axes[0], panels, strict=True):
        width = 0.8 / len(series)
        for k, (name, values) in enumerate(series.items()):
            x = np.arange(len(groups)) + (k - (len(series) - 1) / 2.0) * width
            bars = ax.bar(x, 100.0 * np.array(values), width=width * 0.86, color=SERIES[k], label=name)
            ax.bar_label(bars, fmt="%.0f", fontsize=8, color=INK, padding=2)
        ax.set_xticks(np.arange(len(groups)), groups, fontsize=9, color=INK)
        ax.set_ylim(0, 108)
        ax.set_yticks([0, 25, 50, 75, 100], ["0", "25", "50", "75", "100%"], fontsize=8, color=MUTED)
        ax.grid(axis="y", color=GRID, linewidth=1)
        ax.set_axisbelow(True)
        ax.tick_params(length=0)
        ax.set_title(title, fontsize=11, color=INK, loc="left")
        for side in ("top", "right", "left"):
            ax.spines[side].set_visible(False)
        ax.spines["bottom"].set_color(GRID)
    found = [ax.get_legend_handles_labels() for ax in axes[0]]
    by_name = {label: handle for handles, labels in found for handle, label in zip(handles, labels, strict=True)}
    labels, handles = list(by_name), list(by_name.values())
    fig.legend(
        handles, labels, loc="lower center", ncol=len(labels), frameon=False, fontsize=10, bbox_to_anchor=(0.5, 0.055)
    )
    fig.text(0.5, 0.012, note, ha="center", fontsize=9, color=MUTED)
    fig.tight_layout(rect=(0, 0.13, 1, 1))
    fig.savefig(path, dpi=120, facecolor="white")
    plt.close(fig)


def score_charts(results: pathlib.Path, out: pathlib.Path) -> None:
    """Draw the bar charts of the oracle test, the prototype, the band-input test and the mirror check."""
    types = ["Cold", "Warm", "Stat.", "Occl."]
    codes = ["CF", "WF", "SF", "OF"]
    names = {
        "oracle_2019_dil1": "3 cells, sharp",
        "oracle_2019_dil2_blur1p5": "5 cells, blurred",
        "oracle_2019_dil4_blur3": "9 cells, blurred",
    }
    oracle = {label: json.loads((results / f"{name}.json").read_text())["scores"] for name, label in names.items()}
    bar_panels(
        out / "oracle.png",
        [
            ("Symbols on the analyst's side", types, {k: [v[f"side_{c}"] for c in codes] for k, v in oracle.items()}),
            (
                "Junctions",
                ["Triple points\nfound", "Drawn junctions\nthat are real"],
                {k: [v["triple_point"], v["drawn_junction"]] for k, v in oracle.items()},
            ),
        ],
        "Rule-based step on the analyst's own fronts drawn as bands of three widths. 2019, 730 analyses.",
    )
    proto = json.loads((results / "proto" / "metrics_100_150.json").read_text())
    methods = {
        "Line decoder": "line_decoder_joined",
        "Band head + rules": "bands_plus_rules",
        "Analyst bands + rules": "analyst_bands_plus_rules",
    }
    picked = {name: proto[key] for name, key in methods.items()}
    bar_panels(
        out / "prototype_scores.png",
        [
            (
                "Lines and junctions",
                ["Line\nrecall", "Line\nprecision", "Triple points\nfound", "Drawn junctions\nthat are real"],
                {
                    k: [v["line_recall"], v["line_precision"], v["triple_point"], v["drawn_junction"]]
                    for k, v in picked.items()
                },
            ),
            ("Right front type", types, {k: [v[f"type_{c}"] for c in codes] for k, v in picked.items()}),
            ("Symbols on the analyst's side", types, {k: [v[f"side_{c}"] for c in codes] for k, v in picked.items()}),
        ],
        "Prototype on the 2019 test year, 1,458 analyses. A line match is within 100 km, a junction within 150 km.",
    )
    arms = {"Fields only": "fields_only", "Fields + band loss": "band_loss", "Fields + bands as input": "band_input"}
    scores = {
        name: json.loads((results / f"arm_{key}" / "metrics_lines.json").read_text())["line_decoder_joined_100_150"]
        for name, key in arms.items()
    }
    bar_panels(
        out / "band_input.png",
        [
            (
                "Lines and junctions",
                ["Line\nrecall", "Line\nprecision", "Triple points\nfound", "Drawn junctions\nthat are real"],
                {
                    k: [v["line_recall"], v["line_precision"], v["triple_point"], v["drawn_junction"]]
                    for k, v in scores.items()
                },
            ),
            ("Right front type", types, {k: [v[f"type_{c}"] for c in codes] for k, v in scores.items()}),
        ],
        "Line decoder trained three ways for 9 epochs each. 2019 test year. One run each, so small gaps are not firm.",
    )
    mirror = json.loads((results / "mirror_check.json").read_text())
    sides = mirror["south_mirrored_without_order_reversal"]
    for method, label in (("line_decoder", "line decoder"), ("bands_plus_rules", "band head + rules")):
        series = {"North": mirror["north"][method], "South, mirrored": mirror["south_mirrored"][method]}
        control = {
            **{k: [v[f"side_{c}"] for c in codes] for k, v in series.items()},
            "South, order not reversed": [sides[method][f"side_{c}"] for c in codes],
        }
        bar_panels(
            out / f"mirror_{method}.png",
            [
                (
                    "Lines",
                    ["Line\nrecall", "Line\nprecision"],
                    {k: [v["line_recall"], v["line_precision"]] for k, v in series.items()},
                ),
                ("Right front type", types, {k: [v[f"type_{c}"] for c in codes] for k, v in series.items()}),
                ("Symbols on the analyst's side", types, control),
            ],
            f"Northern network ({label}) against TWC lines, 76 analyses of Jan to Feb 2024.",
        )


def main() -> None:
    """Write every figure."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--results", type=pathlib.Path, required=True)
    parser.add_argument("--era5", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    score_charts(args.results, args.out)

    saved = pickle.loads((args.results / "proto" / "drawings.pkl").read_bytes())
    all_times = np.load(args.work / "times.npy")
    inputs = np.load(args.work / "inputs.npy", mmap_mode="r")
    truth = [scoring.Drawing(fronts, ["left"] * len(fronts), []) for fronts in saved["analyst"]]

    def north_row(k: int) -> tuple[str, dict[str, scoring.Drawing], np.ndarray, np.ndarray, np.ndarray]:
        drawings = {
            "analyst": truth[k],
            "bands_plus_rules": saved["bands_plus_rules"][k],
            "line_decoder": saved["line_decoder"][k],
        }
        mslp = np.array(inputs[int(np.searchsorted(all_times, saved["times"][k])), MSLP_CHANNEL])
        return str(saved["times"][k])[:13] + " UTC", drawings, mslp, LAT, LON

    # Cases are picked by a fixed rule, not by how well a method did: analyses spread evenly through the test
    # year, and the first analyst triple point inside the area in each.
    picks, centers = [], []
    for k in np.linspace(0, len(truth) - 1, 40).astype(int):
        triples = [
            j
            for j in line_labels.find_junctions(saved["analyst"][k], radius_km=50.0)
            if line_labels.junction_kind(j, saved["analyst"][k]) == "CF+OF+WF"
            and 25.0 < j.lat < 70.0
            and 195.0 < j.lon % 360.0 < 315.0
        ]
        if triples and len(picks) < 4:
            picks.append(int(k))
            centers.append((triples[0].lon % 360.0, triples[0].lat))
    area = (LON[0], LON[-1], LAT[0], 75.0)
    map_rows(args.out / "cases_north.png", [north_row(k) for k in picks[:2]], [area] * 2, 130.0)
    zooms = [(x - 22.0, x + 22.0, y - 13.0, y + 13.0) for x, y in centers]
    map_rows(args.out / "cases_triple_points.png", [north_row(k) for k in picks], zooms, 60.0, centers)

    mirror = pickle.loads((args.results / "mirror_check.pkl").read_bytes())
    era5 = xr.open_zarr(args.era5, chunks=None)
    south = mirror["south_mirrored"]
    rows = []
    for k in (len(mirror["times"]) // 4, 3 * len(mirror["times"]) // 4):
        time = mirror["times"][k]
        field = era5["mean_sea_level_pressure"].sel(time=time).sel(latitude=-LAT[::-1], longitude=LON, method="nearest")
        analyst = scoring.Drawing(south["analyst"][k], ["left"] * len(south["analyst"][k]), [])
        drawings = {
            key: mirrored_back(d)
            for key, d in (
                ("analyst", analyst),
                ("bands_plus_rules", south["bands_plus_rules"][k]),
                ("line_decoder", south["line_decoder"][k]),
            )
        }
        rows.append((str(time)[:13] + " UTC", drawings, field.values, -LAT[::-1], LON))
    map_rows(args.out / "cases_south.png", rows, [(LON[0], LON[-1], -75.0, -LAT[0])] * 2, 130.0)


if __name__ == "__main__":
    main()
