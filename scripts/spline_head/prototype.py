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
"""Small prototype: one network, two ways to get front lines out of it.

A small CNN reads ERA5 fields at 1.5 degrees over the WPC analysis area. Two heads share its features:

- a band head, which gives per-pixel front probabilities like FrontFinder does. The rule-based spline step
  (``splines.py`` from frontfinder-app) turns those bands into lines.
- a line decoder, which gives a set of typed lines directly. Each query of a transformer decoder gives one
  front: a type and ``POINTS`` ordered points. The order follows the analyst's order, so the symbols of a
  decoded front go on its left. Training matches queries to analyst fronts one to one (Hungarian matching).

Both are scored against the analyst's lines on a held-out year with ``fronts.line_scoring``. This is a toy (coarse
input, small network, short training). It shows whether a line decoder learns order and junctions at all.

Usage (run the three stages in order):
    PYTHONPATH=src uv run scripts/spline_head/prototype.py build --csb data/csb_raw --era5 data/era5_wb2 \
        --work data/proto
    PYTHONPATH=src uv run scripts/spline_head/prototype.py train --work data/proto --out out/proto
    PYTHONPATH=src uv run scripts/spline_head/prototype.py evaluate --csb data/csb_raw --work data/proto \
        --out out/proto --splines_dir app_splines

``evaluate`` saves every method's test drawings. ``rescore`` scores them again with other distances:
    PYTHONPATH=src uv run scripts/spline_head/prototype.py rescore --work data/proto --out out/proto \
        --match_km 50 --junction_radius_km 75
"""

import argparse
import concurrent.futures
import json
import math
import pathlib
import pickle
import sys
import time

import numpy as np
import scipy.optimize
import torch  # pyrefly: ignore[missing-import]
import torch.nn.functional as F  # noqa: N812  # pyrefly: ignore[missing-import]
import xarray as xr
from label_check import load_bulletins, theta_e  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]

from fronts import line_labels
from fronts import line_scoring as scoring
from fronts.data import csb

TYPES = scoring.TYPES
LAT = np.arange(15.0, 82.6, 1.5)
LON = np.arange(172.5, 337.6, 1.5)
FINE_LAT = np.arange(15.0, 82.6, 0.75)
FINE_LON = np.arange(172.5, 337.6, 0.75)
POINTS = 12
MAX_FRONTS = 64
SURFACE = ["mean_sea_level_pressure", "2m_temperature", "10m_u_component_of_wind", "10m_v_component_of_wind"]
THETA_E_850, U_850, V_850, MSLP = 0, 7, 8, 11
TRAIN_YEARS = [2011, 2012, 2013, 2014, 2015, 2016, 2017, 2018, 2020, 2021]
VAL_YEAR, TEST_YEAR = 2022, 2019


def input_channels(ds: xr.Dataset) -> np.ndarray:
    """Stack the network's input fields for every time of a dataset.

    Args:
        ds: ERA5 fields on (time, level, latitude, longitude), already cut to the model area.

    Returns:
        Float array, dims (time, channel, latitude, longitude), 16 channels.
    """
    t, q = ds["temperature"], ds["specific_humidity"]
    u, v = ds["u_component_of_wind"], ds["v_component_of_wind"]
    channels = [theta_e(t.sel(level=p).values, q.sel(level=p).values, float(p)) for p in (850, 925)]
    channels += [t.sel(level=p).values for p in (850, 925, 1000)]
    channels += [q.sel(level=p).values for p in (850, 925)]
    channels += [wind.sel(level=p).values for p in (850, 925) for wind in (u, v)]
    channels += [ds[name].values for name in SURFACE]
    sin_lat = np.sin(np.radians(ds["latitude"].values))[None, :, None]
    channels.append(np.broadcast_to(sin_lat, channels[0].shape))
    return np.stack(channels, axis=1).astype(np.float32)


def to_unit(lon: np.ndarray, lat: np.ndarray) -> np.ndarray:
    """Map longitudes and latitudes to (x, y) in 0 to 1 across the model area, shape (n, 2)."""
    x = (lon % 360.0 - LON[0]) / (LON[-1] - LON[0])
    y = (lat - LAT[0]) / (LAT[-1] - LAT[0])
    return np.clip(np.column_stack([x, y]), 0.0, 1.0)


def from_unit(xy: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Map (x, y) in 0 to 1 back to longitudes and latitudes."""
    return LON[0] + xy[:, 0] * (LON[-1] - LON[0]), LAT[0] + xy[:, 1] * (LAT[-1] - LAT[0])


def fixed_points(front: csb.FrontLine) -> np.ndarray:
    """Return ``POINTS`` points spaced evenly along a front, in its order, as unit (x, y)."""
    lon = np.unwrap(front.lon, period=360.0)
    dist = np.concatenate(
        [[0.0], np.cumsum(line_labels.haversine_km(lon[:-1], front.lat[:-1], lon[1:], front.lat[1:]))]
    )
    targets = np.linspace(0.0, dist[-1], POINTS)
    return to_unit(np.interp(targets, dist, lon), np.interp(targets, dist, front.lat))


def analyst_fronts(bulletin: csb.Bulletin) -> list[csb.FrontLine]:
    """Return the cold, warm, stationary and occluded fronts of a bulletin that have some length."""
    return [f for f in bulletin.fronts if f.front_type in TYPES and np.ptp(f.lon) + np.ptp(f.lat) > 0]


def build(args: argparse.Namespace) -> None:
    """Write the training arrays: inputs, band targets, line targets and times."""
    years = sorted([*TRAIN_YEARS, VAL_YEAR, TEST_YEAR])
    bulletins = load_bulletins(args.csb, years)
    inputs, bands, lines, classes, times = [], [], [], [], []
    for year in years:
        ds = xr.open_zarr(args.era5 / f"{year}.zarr", chunks=None)
        # The stored coordinates carry rounding noise, so pick the grid points by nearest value.
        ds = ds.sel(latitude=LAT, longitude=LON, method="nearest", tolerance=0.01).load()
        keep = [i for i, t in enumerate(ds["time"].values.astype("datetime64[m]")) if t in bulletins]
        ds = ds.isel(time=keep)
        inputs.append(input_channels(ds))
        for t in ds["time"].values.astype("datetime64[m]"):
            fronts = analyst_fronts(bulletins[t])[:MAX_FRONTS]
            bands.append(line_labels.rasterize_bands(fronts, TYPES, FINE_LAT, FINE_LON, dilation=1).astype(np.uint8))
            line = np.zeros((MAX_FRONTS, POINTS, 2), dtype=np.float32)
            kind = np.full(MAX_FRONTS, -1, dtype=np.int64)
            for k, front in enumerate(fronts):
                line[k], kind[k] = fixed_points(front), TYPES.index(front.front_type)
            lines.append(line)
            classes.append(kind)
            times.append(t)
        print(f"{year}: {len(keep)} analyses", flush=True)
    args.work.mkdir(parents=True, exist_ok=True)
    np.save(args.work / "inputs.npy", np.concatenate(inputs))
    np.save(args.work / "bands.npy", np.stack(bands))
    np.save(args.work / "lines.npy", np.stack(lines))
    np.save(args.work / "classes.npy", np.stack(classes))
    np.save(args.work / "times.npy", np.array(times))


class Block(nn.Module):
    """A residual block of two 3x3 convolutions."""

    def __init__(self, width: int, dilation: int) -> None:
        super().__init__()
        self.body = nn.Sequential(
            nn.Conv2d(width, width, 3, padding=dilation, dilation=dilation),
            nn.GroupNorm(8, width),
            nn.GELU(),
            nn.Conv2d(width, width, 3, padding=1),
            nn.GroupNorm(8, width),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Apply the block."""
        return F.gelu(x + self.body(x))


def position_code(d_model: int, height: int, width: int) -> torch.Tensor:
    """Return a fixed sine and cosine code of each grid position, shape (d_model, height, width)."""
    freq = torch.exp(torch.arange(0, d_model // 2, 2) * (-math.log(10000.0) / (d_model // 2)))
    y = torch.arange(height)[:, None] * freq[None, :]
    x = torch.arange(width)[:, None] * freq[None, :]
    code_y = torch.cat([y.sin(), y.cos()], dim=1)[:, None, :].expand(height, width, -1)
    code_x = torch.cat([x.sin(), x.cos()], dim=1)[None, :, :].expand(height, width, -1)
    return torch.cat([code_y, code_x], dim=2).permute(2, 0, 1)


class FrontNet(nn.Module):
    """A small CNN with a band head and a line decoder.

    Args:
        channels: Number of input fields.
        width: Channels of the CNN.
        d_model: Width of the line decoder.
        queries: Most fronts the decoder can give.
        layers: Decoder layers. Each one gives a full set of fronts, and every set is trained.
    """

    def __init__(self, channels: int = 16, width: int = 128, d_model: int = 192, queries: int = 64, layers: int = 4):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(channels, width, 3, padding=1), nn.GroupNorm(8, width), nn.GELU())
        self.blocks = nn.Sequential(*[Block(width, d) for d in (1, 2, 4, 1, 2, 4, 1, 1)])
        self.band_stem = nn.Conv2d(width, 32, 3, padding=1)
        self.band_head = nn.Sequential(nn.Conv2d(32, 32, 3, padding=1), nn.GELU(), nn.Conv2d(32, len(TYPES), 1))
        # The decoder reads the features at half resolution. Attention over the full grid is the slowest
        # part of the network on the Spark.
        self.project = nn.Conv2d(width, d_model, 3, stride=2, padding=1)
        self.register_buffer("position", position_code(d_model, (len(LAT) + 1) // 2, (len(LON) + 1) // 2))
        self.query = nn.Embedding(queries, d_model)
        self.layers = nn.ModuleList(
            nn.TransformerDecoderLayer(d_model, 8, 512, dropout=0.0, batch_first=True, norm_first=True)
            for _ in range(layers)
        )
        self.norm = nn.LayerNorm(d_model)
        self.class_head = nn.Linear(d_model, len(TYPES) + 1)
        self.point_head = nn.Sequential(nn.Linear(d_model, d_model), nn.GELU(), nn.Linear(d_model, 2 * POINTS))

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, list[tuple[torch.Tensor, torch.Tensor]]]:
        """Run the network.

        Args:
            x: Standardized input fields, shape (batch, channel, latitude, longitude).

        Returns:
            Band logits on the 0.75 degree grid, shape (batch, type, latitude, longitude), and for each
            decoder layer the class logits (batch, query, type + 1) and points (batch, query, POINTS, 2).
        """
        # The CNN and the decoder run in half precision for speed. The two small output heads run in
        # full precision, because half precision cannot place a point finely enough.
        with torch.autocast("cuda", dtype=torch.bfloat16):
            features = self.blocks(self.stem(x))
            size = (len(FINE_LAT), len(FINE_LON))
            bands = self.band_head(
                F.interpolate(self.band_stem(features), size=size, mode="bilinear", align_corners=True)
            )
            memory = (self.project(features) + self.position).flatten(2).transpose(1, 2)
            query = self.query.weight[None].expand(len(x), -1, -1)
            outs = []
            for layer in self.layers:
                query = layer(query, memory)
                outs.append(self.norm(query))
        sets = [
            (self.class_head(out.float()), self.point_head(out.float()).sigmoid().unflatten(2, (POINTS, 2)))
            for out in outs
        ]
        return bands.float(), sets


def set_loss(logits: torch.Tensor, points: torch.Tensor, lines: torch.Tensor, classes: torch.Tensor) -> torch.Tensor:
    """Match decoded fronts to analyst fronts one to one and return the loss of that match.

    Points are compared in order, so a front decoded backwards counts as wrong.

    Args:
        logits: Class logits, shape (batch, query, type + 1). The last class means "no front".
        points: Decoded points, shape (batch, query, POINTS, 2).
        lines: Analyst points, shape (batch, MAX_FRONTS, POINTS, 2).
        classes: Analyst front types, shape (batch, MAX_FRONTS), -1 where there is no front.

    Returns:
        Cross-entropy of the classes plus 5 times the mean absolute error of the matched points.
    """
    with torch.no_grad():
        prob = logits.softmax(-1)
        distance = torch.cdist(points.flatten(2), lines.flatten(2), p=1) / (2 * POINTS)
        cost = (5.0 * distance - prob.gather(2, classes.clamp(min=0)[:, None, :].expand(-1, prob.shape[1], -1))).cpu()
    target = torch.full(logits.shape[:2], len(TYPES), dtype=torch.long, device=logits.device)
    batch_index, query_index, front_index = [], [], []
    for b in range(len(logits)):
        n = int((classes[b] >= 0).sum())
        rows, cols = scipy.optimize.linear_sum_assignment(cost[b, :, :n].numpy())
        batch_index += [b] * len(rows)
        query_index += rows.tolist()
        front_index += cols.tolist()
    target[batch_index, query_index] = classes[batch_index, front_index]
    weight = torch.ones(len(TYPES) + 1, device=logits.device)
    weight[-1] = 0.1
    loss = F.cross_entropy(logits.flatten(0, 1), target.flatten(), weight=weight)
    if batch_index:
        loss = loss + 5.0 * (points[batch_index, query_index] - lines[batch_index, front_index]).abs().mean()
    return loss


def total_loss(
    model: FrontNet,
    x: torch.Tensor,
    bands: torch.Tensor,
    lines: torch.Tensor,
    classes: torch.Tensor,
    band_weight: float = 1.0,
) -> tuple[torch.Tensor, float, float]:
    """Return the weighted band loss plus the line loss of every decoder layer, and the two parts as floats."""
    band_logits, sets = model(x)
    band = F.binary_cross_entropy_with_logits(band_logits, bands, pos_weight=torch.tensor(3.0, device=x.device))
    line = torch.stack([set_loss(logits, points, lines, classes) for logits, points in sets]).mean()
    return band_weight * band + line, float(band.detach()), float(line.detach())


def train(args: argparse.Namespace) -> None:
    """Train the network and save the weights with the lowest validation loss.

    ``--band_weight 0`` trains the line decoder with no band loss. ``--band_input`` adds the band
    probabilities written by the ``bands`` stage as input channels (a stand-in for FrontFinder output).
    """
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    torch.backends.cudnn.benchmark = True
    times = np.load(args.work / "times.npy")
    years = times.astype("datetime64[Y]").astype(int) + 1970
    train_index = np.flatnonzero(np.isin(years, TRAIN_YEARS))[: args.limit]
    val_index = np.flatnonzero(years == VAL_YEAR)[: args.limit]
    inputs = torch.from_numpy(np.load(args.work / "inputs.npy"))
    mean = inputs[train_index].mean(dim=(0, 2, 3), keepdim=True)
    std = inputs[train_index].std(dim=(0, 2, 3), keepdim=True)
    inputs = (inputs - mean) / std
    if args.band_input:
        inputs = torch.cat([inputs, torch.from_numpy(np.load(args.work / "bands_pred.npy")).float()], dim=1)
    inputs = inputs.to(device)
    bands = torch.from_numpy(np.load(args.work / "bands.npy")).to(device)
    lines = torch.from_numpy(np.load(args.work / "lines.npy")).to(device)
    classes = torch.from_numpy(np.load(args.work / "classes.npy")).to(device)
    model = FrontNet(channels=inputs.shape[1]).to(device)
    steps = args.epochs * math.ceil(len(train_index) / args.batch)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    log, best, start = [], float("inf"), time.time()
    for epoch in range(args.epochs):
        model.train()
        sums = np.zeros(2)
        order = torch.from_numpy(np.random.default_rng(epoch).permutation(train_index))
        for batch in order.split(args.batch):
            loss, band, line = total_loss(
                model, inputs[batch], bands[batch].float(), lines[batch], classes[batch], args.band_weight
            )
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            schedule.step()
            sums += np.array([band, line]) * len(batch)
        model.eval()
        val = np.zeros(2)
        with torch.no_grad():
            for batch in torch.from_numpy(val_index).split(256):
                _, band, line = total_loss(model, inputs[batch], bands[batch].float(), lines[batch], classes[batch])
                val += np.array([band, line]) * len(batch)
        row = {
            "epoch": epoch,
            "train_band": sums[0] / len(train_index),
            "train_line": sums[1] / len(train_index),
            "val_band": val[0] / len(val_index),
            "val_line": val[1] / len(val_index),
            "minutes": (time.time() - start) / 60,
        }
        log.append(row)
        print(json.dumps(row), flush=True)
        if args.band_weight * row["val_band"] + row["val_line"] < best:
            best = args.band_weight * row["val_band"] + row["val_line"]
            torch.save({"model": model.state_dict(), "mean": mean, "std": std, "epoch": epoch}, args.out / "model.pt")
        (args.out / "train_log.json").write_text(json.dumps(log, indent=1))


def load_model(out: pathlib.Path) -> tuple[FrontNet, dict]:
    """Load the saved network and its input statistics onto the GPU, or the CPU when there is no GPU."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    saved = torch.load(out / "model.pt", map_location=device)
    model = FrontNet(channels=saved["model"]["stem.0.weight"].shape[1]).to(device)
    model.load_state_dict(saved["model"])
    return model.eval(), saved


def predict(
    model: FrontNet, saved: dict, raw: np.ndarray, band_input: np.ndarray | None, index: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run the network on some analyses.

    Args:
        model: The network.
        saved: Its checkpoint, with the mean and standard deviation of the input fields.
        raw: Input fields of every analysis, not standardized.
        band_input: Band probabilities to add as input channels, or None when the network takes none.
        index: Which analyses to run.

    Returns:
        Band probabilities, and the class logits and points of the last decoder layer.
    """
    mean, std = saved["mean"], saved["std"]
    band, logit, point = [], [], []
    with torch.no_grad():
        for batch in torch.from_numpy(index).split(128):
            x = (torch.from_numpy(raw[batch.numpy()]).to(mean.device) - mean) / std
            if band_input is not None:
                x = torch.cat([x, torch.from_numpy(band_input[batch.numpy()]).float().to(mean.device)], dim=1)
            band_logits, sets = model(x)
            band.append(band_logits.sigmoid().cpu().numpy())
            logit.append(sets[-1][0].cpu().numpy())
            point.append(sets[-1][1].cpu().numpy())
    return np.concatenate(band), np.concatenate(logit), np.concatenate(point)


def write_bands(args: argparse.Namespace) -> None:
    """Write the saved network's band probabilities for every analysis, on the input grid.

    They stand in for FrontFinder output when a second network takes them as input channels.
    """
    model, saved = load_model(args.out)
    raw = np.load(args.work / "inputs.npy")
    bands, _, _ = predict(model, saved, raw, None, np.arange(len(raw)))
    coarse = F.max_pool2d(torch.from_numpy(bands), 3, stride=2, padding=1)
    np.save(args.work / "bands_pred.npy", coarse.numpy().astype(np.float16))


def decoded_drawing(logits: np.ndarray, points: np.ndarray, threshold: float) -> scoring.Drawing:
    """Turn one analysis's decoder output into a drawing. Symbols go on the left of each decoded front."""
    prob = np.exp(logits - logits.max(axis=1, keepdims=True))
    prob = prob / prob.sum(axis=1, keepdims=True)
    fronts = []
    for q in np.flatnonzero(prob[:, :-1].max(axis=1) >= threshold):
        lon, lat = from_unit(points[q])
        fronts.append(csb.FrontLine(TYPES[int(prob[q, :-1].argmax())], lon, lat))
    return scoring.Drawing(fronts, ["left"] * len(fronts), [(f.lon, f.lat) for f in fronts])


def rule_drawing(job: tuple) -> scoring.Drawing:
    """Run the rule-based spline step on one analysis's bands. Runs in a worker process."""
    splines_dir, bands, previous_bands, fields, threshold = job
    sys.path.insert(0, splines_dir)
    import splines  # pyrefly: ignore[missing-import]

    def dataset(values: np.ndarray) -> xr.Dataset:
        coords = {"latitude": FINE_LAT, "longitude": FINE_LON}
        return xr.Dataset({t: (("latitude", "longitude"), values[k]) for k, t in enumerate(TYPES)}, coords=coords)

    def field(values: np.ndarray) -> xr.DataArray:
        return xr.DataArray(values, dims=("latitude", "longitude"), coords={"latitude": LAT, "longitude": LON})

    config = splines.SplineConfig(threshold=threshold)
    previous = None if previous_bands is None else splines.extract_fronts(dataset(previous_bands), config)
    boundaries = splines.extract_fronts(dataset(bands), config, *(field(f) for f in fields), previous=previous)
    sections = [s for b in boundaries for line in b.lines for s in line]
    return scoring.Drawing(
        [csb.FrontLine(s.front_type, s.lon, s.lat) for s in sections],
        [s.symbol_side for s in sections],
        [
            (np.concatenate([s.lon for s in ln]), np.concatenate([s.lat for s in ln]))
            for b in boundaries
            for ln in b.lines
        ],
    )


def score_all(
    analyst: list[list[csb.FrontLine]],
    drawings: list[scoring.Drawing],
    drawn_join_km: float,
    match_km: float = 100.0,
    junction_radius_km: float = 150.0,
) -> dict:
    """Score the drawings of many analyses and return the scores and the lines drawn per analysis."""
    totals = scoring.total(
        scoring.score(fronts, drawing, match_km, junction_radius_km, drawn_join_km)
        for fronts, drawing in zip(analyst, drawings, strict=True)
    )
    scores = scoring.ratios(totals)
    recall, precision = scores.get("line_recall", 0.0), scores.get("line_precision", 0.0)
    scores["line_f1"] = round(2 * recall * precision / max(recall + precision, 1e-9), 4)
    scores["sections_per_analysis"] = round(sum(len(d.sections) for d in drawings) / len(drawings), 2)
    scores["analyst_fronts_per_analysis"] = round(sum(len(a) for a in analyst) / len(analyst), 2)
    scores["three_arm_junctions_drawn_per_analysis"] = round(totals.get("drawn_junction_all", 0.0) / len(drawings), 2)
    scores["three_arm_junctions_analyst_per_analysis"] = round(
        (totals.get("triple_point_all", 0.0) + totals.get("other_junction_all", 0.0)) / len(drawings), 2
    )
    return scores


def joined_drawing(drawing: scoring.Drawing, radius_km: float) -> scoring.Drawing:
    """Move the decoded front ends that nearly meet to shared points, as the analyst's fronts have."""
    fronts = line_labels.join_ends(drawing.sections, radius_km)
    return scoring.Drawing(fronts, drawing.sides, [(f.lon, f.lat) for f in fronts])


def score_methods(saved: dict, match_km: float, junction_radius_km: float) -> dict:
    """Score every method's test drawings with one pair of distances.

    Args:
        saved: The analyst's fronts and each method's drawings, as written by ``evaluate``.
        match_km: How close a drawn point and an analyst point must be to count as the same front.
        junction_radius_km: How close arms must come to a junction to count as meeting there.

    Returns:
        The scores of each method. The decoder is scored as decoded (ends within 100 km count as one place)
        and with those ends moved to shared points (then ends must be within 25 km, as for the rules).
    """
    analyst, radii = saved["analyst"], (match_km, junction_radius_km)
    joined = [joined_drawing(d, 100.0) for d in saved["line_decoder"]]
    return {
        "match_km": match_km,
        "junction_radius_km": junction_radius_km,
        "line_decoder": score_all(analyst, saved["line_decoder"], 100.0, *radii),
        "line_decoder_joined": score_all(analyst, joined, 25.0, *radii),
        "bands_plus_rules": score_all(analyst, saved["bands_plus_rules"], 25.0, *radii),
        "analyst_bands_plus_rules": score_all(analyst, saved["analyst_bands_plus_rules"], 25.0, *radii),
    }


def rescore(args: argparse.Namespace) -> None:
    """Score the saved test drawings again with other distances. Needs no GPU."""
    saved = pickle.loads((args.out / "drawings.pkl").read_bytes())
    result = score_methods(saved, args.match_km, args.junction_radius_km)
    name = f"metrics_{args.match_km:.0f}_{args.junction_radius_km:.0f}.json"
    (args.out / name).write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def plot_cases(path: pathlib.Path, cases: list[tuple], mslp: np.ndarray) -> None:
    """Draw analyst, decoder and rule lines side by side for a few analyses.

    Args:
        path: PNG file to write.
        cases: (title, analyst drawing, decoder drawing, rule drawing) for each analysis.
        mslp: Sea level pressure (Pa) of each case, dims (case, latitude, longitude), drawn as contours.
    """
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    colors = {"CF": "#1f5fd0", "WF": "#d03030", "SF": "#2e9e4f", "OF": "#8a2be2"}
    fig, axes = plt.subplots(len(cases), 3, figsize=(21, 4.6 * len(cases)), squeeze=False)
    for row, (title, *drawings) in enumerate(cases):
        for col, (name, drawing) in enumerate(zip(("Analyst", "Line decoder", "Bands + rules"), drawings, strict=True)):
            ax = axes[row, col]
            ax.contour(LON, LAT, mslp[row] / 100.0, levels=np.arange(940, 1060, 8), colors="0.75", linewidths=0.6)
            for section, side in zip(drawing.sections, drawing.sides, strict=True):
                lon, lat = line_labels.resample(section.lon, section.lat, 150.0)
                lon = lon % 360.0
                ax.plot(lon, lat, color=colors[section.front_type], linewidth=2.0)
                east, north = line_labels.left_normals(lon, lat)
                sign = 1.0 if side == "left" else -1.0
                tick_lon, tick_lat = line_labels.offset_points(lon, lat, sign * east * 110.0, sign * north * 110.0)
                ax.plot([lon, tick_lon], [lat, tick_lat], color=colors[section.front_type], linewidth=1.0)
            ax.set_xlim(LON[0], LON[-1])
            ax.set_ylim(LAT[0], LAT[-1] - 7.5)
            ax.set_title(f"{name}, {title}", fontsize=11)
    handles = [plt.Line2D([], [], color=c, linewidth=2, label=t) for t, c in colors.items()]
    fig.legend(handles=handles, loc="lower center", ncol=4, frameon=False)
    fig.suptitle("Ticks show the symbol side. Grey lines are sea level pressure every 8 hPa.", fontsize=12)
    fig.tight_layout(rect=(0, 0.02, 1, 0.98))
    fig.savefig(path, dpi=110)


def evaluate(args: argparse.Namespace) -> None:
    """Score the line decoder and the band head plus rules on the test year."""
    model, saved = load_model(args.out)
    times = np.load(args.work / "times.npy")
    years = times.astype("datetime64[Y]").astype(int) + 1970
    raw = np.load(args.work / "inputs.npy")
    target_bands = np.load(args.work / "bands.npy")
    bulletins = load_bulletins(args.csb, [VAL_YEAR, TEST_YEAR])

    def predict_index(index: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        return predict(model, saved, raw, None, index)

    def rule_drawings(index: np.ndarray, bands: np.ndarray, threshold: float) -> list[scoring.Drawing]:
        jobs = []
        for k, i in enumerate(index):
            follows = k > 0 and times[i] - times[index[k - 1]] == np.timedelta64(6, "h")
            fields = (raw[i, THETA_E_850], raw[i, U_850], raw[i, V_850])
            jobs.append((args.splines_dir, bands[k], bands[k - 1] if follows else None, fields, threshold))
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
            return list(pool.map(rule_drawing, jobs, chunksize=4))

    def analyst(index: np.ndarray) -> list[list[csb.FrontLine]]:
        return [analyst_fronts(bulletins[t]) for t in times[index].astype("datetime64[m]")]

    # Pick each method's threshold on part of the validation year, by line F1.
    val_index = np.flatnonzero(years == VAL_YEAR)[::8][: args.limit]
    val_bands, val_logits, val_points = predict_index(val_index)
    val_analyst = analyst(val_index)
    tuning = {"decoder": {}, "rules": {}}
    for threshold in (0.3, 0.4, 0.5, 0.6, 0.7):
        decoded = [decoded_drawing(lg, pt, threshold) for lg, pt in zip(val_logits, val_points, strict=True)]
        tuning["decoder"][threshold] = score_all(val_analyst, decoded, 100.0)["line_f1"]
        tuning["rules"][threshold] = score_all(val_analyst, rule_drawings(val_index, val_bands, threshold), 25.0)[
            "line_f1"
        ]
    decoder_threshold = max(tuning["decoder"], key=lambda t: tuning["decoder"][t])
    rule_threshold = max(tuning["rules"], key=lambda t: tuning["rules"][t])

    test_index = np.flatnonzero(years == TEST_YEAR)[: args.limit]
    bands, logits, points = predict_index(test_index)
    test_analyst = analyst(test_index)
    decoded = [decoded_drawing(lg, pt, decoder_threshold) for lg, pt in zip(logits, points, strict=True)]
    ruled = rule_drawings(test_index, bands, rule_threshold)
    perfect = rule_drawings(test_index, target_bands[test_index].astype(np.float32), 0.25)
    drawings = {
        "times": times[test_index],
        "analyst": test_analyst,
        "line_decoder": decoded,
        "bands_plus_rules": ruled,
        "analyst_bands_plus_rules": perfect,
    }
    (args.out / "drawings.pkl").write_bytes(pickle.dumps(drawings))
    result = {
        "test_year": TEST_YEAR,
        "analyses": len(test_index),
        "best_epoch": saved["epoch"],
        "parameters": sum(p.numel() for p in model.parameters()),
        "threshold_tuning_line_f1": tuning,
        **score_methods(drawings, args.match_km, args.junction_radius_km),
    }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))
    picks = np.linspace(0, len(test_index) - 1, 8).astype(int)[1:-1]
    cases = []
    for k in picks:
        truth = scoring.Drawing(test_analyst[k], ["left"] * len(test_analyst[k]), [])
        cases.append((str(times[test_index[k]])[:13] + " UTC", truth, decoded[k], ruled[k]))
    plot_cases(args.out / "cases.png", cases, raw[test_index[picks], MSLP])


def evaluate_lines(args: argparse.Namespace) -> None:
    """Score only the line decoder of a saved network on the test year. It compares training variants."""
    model, saved = load_model(args.out)
    times = np.load(args.work / "times.npy")
    years = times.astype("datetime64[Y]").astype(int) + 1970
    raw = np.load(args.work / "inputs.npy")
    takes_bands = saved["model"]["stem.0.weight"].shape[1] > raw.shape[1]
    band_input = np.load(args.work / "bands_pred.npy") if takes_bands else None
    bulletins = load_bulletins(args.csb, [VAL_YEAR, TEST_YEAR])

    def decoded(index: np.ndarray) -> tuple[list[list[csb.FrontLine]], np.ndarray, np.ndarray]:
        _, logits, points = predict(model, saved, raw, band_input, index)
        return [analyst_fronts(bulletins[t]) for t in times[index].astype("datetime64[m]")], logits, points

    val_analyst, val_logits, val_points = decoded(np.flatnonzero(years == VAL_YEAR)[::8][: args.limit])
    tuning = {
        threshold: score_all(
            val_analyst,
            [decoded_drawing(lg, pt, threshold) for lg, pt in zip(val_logits, val_points, strict=True)],
            100.0,
        )["line_f1"]
        for threshold in (0.3, 0.4, 0.5, 0.6, 0.7)
    }
    threshold = max(tuning, key=lambda t: tuning[t])
    analyst, logits, points = decoded(np.flatnonzero(years == TEST_YEAR)[: args.limit])
    drawings = [decoded_drawing(lg, pt, threshold) for lg, pt in zip(logits, points, strict=True)]
    joined = [joined_drawing(d, 100.0) for d in drawings]
    result = {
        "analyses": len(analyst),
        "best_epoch": saved["epoch"],
        "takes_band_input": bool(takes_bands),
        "threshold": threshold,
        "line_decoder_100_150": score_all(analyst, drawings, 100.0, 100.0, 150.0),
        "line_decoder_joined_100_150": score_all(analyst, joined, 25.0, 100.0, 150.0),
        "line_decoder_joined_50_75": score_all(analyst, joined, 25.0, 50.0, 75.0),
    }
    (args.out / "metrics_lines.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["build", "train", "evaluate", "rescore", "bands", "evaluate_lines"])
    parser.add_argument("--csb", type=pathlib.Path)
    parser.add_argument("--era5", type=pathlib.Path)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--out", type=pathlib.Path)
    parser.add_argument("--splines_dir")
    parser.add_argument("--epochs", type=int, default=80)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--limit", type=int, default=None, help="Use only the first n analyses (smoke test)")
    parser.add_argument("--workers", type=int, default=12)
    parser.add_argument("--band_weight", type=float, default=1.0, help="Weight of the band loss in training")
    parser.add_argument("--band_input", action="store_true", help="Add predicted bands as input channels")
    parser.add_argument("--match_km", type=float, default=100.0, help="Reach of a line match in the scores")
    parser.add_argument("--junction_radius_km", type=float, default=150.0, help="Reach of a junction in the scores")
    args = parser.parse_args()
    stages = {
        "build": build,
        "train": train,
        "evaluate": evaluate,
        "rescore": rescore,
        "bands": write_bands,
        "evaluate_lines": evaluate_lines,
    }
    stages[args.stage](args)


if __name__ == "__main__":
    main()
