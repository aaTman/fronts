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
"""Three grid heads (centerline, junction map, symbol-side arrows) on the frozen prototype network.

The backbone is the trained prototype of ``prototype.py`` (its stem, residual blocks and band head), frozen. It
stands in for the frozen FrontFinder UNet3+, whose weights are not on the Spark. The heads read its last feature
map and its band probabilities. ``fronts.grid_trace`` turns the head outputs into lines.

Usage (run the stages in order; ``targets`` needs no GPU):
    PYTHONPATH=src uv run scripts/grid_heads/grid_heads.py targets --csb data/csb_raw --work data/proto \
        --out data/grid_heads --workers 4
    PYTHONPATH=src uv run scripts/grid_heads/grid_heads.py train --work data/proto --targets data/grid_heads \
        --backbone out/proto --out out/grid_heads
    PYTHONPATH=src uv run scripts/grid_heads/grid_heads.py evaluate --csb data/csb_raw --work data/proto \
        --targets data/grid_heads --backbone out/proto --out out/grid_heads
"""

import argparse
import concurrent.futures
import json
import math
import os
import pathlib
import pickle
import sys
import time

import numpy as np
import torch  # pyrefly: ignore[missing-import]
import torch.nn.functional as F  # noqa: N812  # pyrefly: ignore[missing-import]
from torch import nn  # pyrefly: ignore[missing-import]

sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "spline_head"))
from label_check import load_bulletins  # pyrefly: ignore[missing-import]
from prototype import (  # pyrefly: ignore[missing-import]
    FINE_LAT,
    FINE_LON,
    TEST_YEAR,
    TRAIN_YEARS,
    VAL_YEAR,
    FrontNet,
    analyst_fronts,
    load_model,
    score_all,
)

from fronts import grid_targets, grid_trace, line_scoring

JUNCTION_RADIUS_KM = 100.0
ARROW_SCALE = 127


def front_targets(fronts: list) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build the three targets of one analysis on the band-head grid, stored as small integers."""
    centre = grid_targets.centerline(fronts, FINE_LAT, FINE_LON).astype(np.uint8)
    junctions = grid_targets.junction_map(fronts, FINE_LAT, FINE_LON, JUNCTION_RADIUS_KM).astype(np.uint8)
    arrows = np.rint(grid_targets.side_arrows(fronts, FINE_LAT, FINE_LON) * ARROW_SCALE).astype(np.int8)
    return centre, junctions, arrows


def targets(args: argparse.Namespace) -> None:
    """Write the three targets of every analysis in ``times.npy``. Runs on the CPU at low priority."""
    times = np.load(args.work / "times.npy").astype("datetime64[m]")
    years = sorted({int(t.astype("datetime64[Y]").astype(int)) + 1970 for t in times})
    bulletins = load_bulletins(args.csb, years)
    jobs = [analyst_fronts(bulletins[t]) for t in times]
    args.out.mkdir(parents=True, exist_ok=True)
    start = time.time()
    with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=os.nice, initargs=(19,)) as pool:
        results = []
        for k, result in enumerate(pool.map(front_targets, jobs, chunksize=16)):
            results.append(result)
            if k % 1000 == 0:
                print(f"{k}/{len(jobs)} {time.time() - start:.0f}s", flush=True)
    for name, k in (("centre", 0), ("junctions", 1), ("arrows", 2)):
        np.save(args.out / f"{name}.npy", np.stack([r[k] for r in results]))


class Heads(nn.Module):
    """Three small convolution heads on the frozen backbone.

    Args:
        backbone: The trained prototype network. Its parameters are frozen.
    """

    def __init__(self, backbone: FrontNet) -> None:
        super().__init__()
        self.backbone = backbone.eval().requires_grad_(False)
        self.reduce = nn.Sequential(nn.Conv2d(128, 64, 3, padding=1), nn.GELU())
        self.trunk = nn.Sequential(nn.Conv2d(64 + 4, 64, 3, padding=1), nn.GELU())
        self.centre = self.head(1)
        self.junction = self.head(3)
        self.arrow = self.head(2)

    @staticmethod
    def head(out: int) -> nn.Sequential:
        """Return a head with two 3x3 convolutions and one 1x1 output layer."""
        return nn.Sequential(
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, 64, 3, padding=1),
            nn.GELU(),
            nn.Conv2d(64, out, 1),
        )

    def train(self, mode: bool = True) -> "Heads":
        """Switch the heads to training mode and keep the backbone in evaluation mode."""
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        """Run the frozen backbone and the heads.

        Args:
            x: Standardized input fields, shape (batch, channel, latitude, longitude).

        Returns:
            Band probabilities (batch, 4, lat, lon), centerline logits (batch, lat, lon), junction logits
            (batch, 3, lat, lon), and unit side arrows (batch, 2, lat, lon), all on the band-head grid.
        """
        size = (len(FINE_LAT), len(FINE_LON))
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
            features = self.backbone.blocks(self.backbone.stem(x))
            stem = self.backbone.band_stem(features)
            bands = self.backbone.band_head(F.interpolate(stem, size=size, mode="bilinear", align_corners=True))
        bands = bands.float().sigmoid()
        fine = F.interpolate(self.reduce(features.float()), size=size, mode="bilinear", align_corners=True)
        shared = self.trunk(torch.cat([fine, bands], dim=1))
        return bands, self.centre(shared)[:, 0], self.junction(shared), F.normalize(self.arrow(shared), dim=1)


def head_loss(
    out: tuple[torch.Tensor, ...], centre: torch.Tensor, junctions: torch.Tensor, arrows: torch.Tensor
) -> tuple[torch.Tensor, dict[str, float]]:
    """Return the loss of the three heads and each part of it.

    The centerline and junction targets are sparse, so their cross entropy weights the lines up. Arrows are
    scored only on centerline cells, by the angle to the target.
    """
    _, centre_logit, junction_logit, arrow = out
    centre, junctions, arrows = centre.float(), junctions.float(), arrows.float() / ARROW_SCALE
    c = F.binary_cross_entropy_with_logits(centre_logit, centre, pos_weight=torch.tensor(20.0, device=centre.device))
    j = F.binary_cross_entropy_with_logits(
        junction_logit, junctions, pos_weight=torch.tensor(50.0, device=centre.device)
    )
    on_line = centre > 0
    a = (1 - (arrow * arrows).sum(dim=1))[on_line].mean() if on_line.any() else arrow.sum() * 0
    return c + j + a, {"centre": c.item(), "junction": j.item(), "arrow": a.item()}


def load_split(args: argparse.Namespace, device: torch.device) -> dict:
    """Load the inputs, standardize them like the backbone, and return the split indexes and targets."""
    times = np.load(args.work / "times.npy")
    years = times.astype("datetime64[Y]").astype(int) + 1970
    _, saved = load_model(args.backbone)
    inputs = (torch.from_numpy(np.load(args.work / "inputs.npy")).to(device) - saved["mean"]) / saved["std"]
    return {
        "times": times,
        "years": years,
        "inputs": inputs,
        "centre": torch.from_numpy(np.load(args.targets / "centre.npy")).to(device),
        "junctions": torch.from_numpy(np.load(args.targets / "junctions.npy")).to(device),
        "arrows": torch.from_numpy(np.load(args.targets / "arrows.npy")).to(device),
    }


def train(args: argparse.Namespace) -> None:
    """Train the heads and save the weights with the lowest validation loss."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    torch.manual_seed(0)
    data = load_split(args, device)
    train_index = np.flatnonzero(np.isin(data["years"], TRAIN_YEARS))[: args.limit]
    val_index = np.flatnonzero(data["years"] == VAL_YEAR)[: args.limit]
    backbone, _ = load_model(args.backbone)
    model = Heads(backbone).to(device)
    trainable = [p for p in model.parameters() if p.requires_grad]
    steps = args.epochs * math.ceil(len(train_index) / args.batch)
    optimizer = torch.optim.AdamW(trainable, lr=args.lr, weight_decay=1e-4)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=steps, pct_start=0.05)
    args.out.mkdir(parents=True, exist_ok=True)
    log, best, start = [], float("inf"), time.time()
    for epoch in range(args.epochs):
        model.train()
        order = torch.from_numpy(np.random.default_rng(epoch).permutation(train_index))
        train_loss = 0.0
        for batch in order.split(args.batch):
            out = model(data["inputs"][batch])
            loss, _ = head_loss(out, data["centre"][batch], data["junctions"][batch], data["arrows"][batch])
            optimizer.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(trainable, 1.0)
            optimizer.step()
            schedule.step()
            train_loss += loss.item() * len(batch)
        model.eval()
        val, parts = 0.0, {"centre": 0.0, "junction": 0.0, "arrow": 0.0}
        with torch.no_grad():
            for batch in torch.from_numpy(val_index).split(args.batch):
                out = model(data["inputs"][batch])
                loss, each = head_loss(out, data["centre"][batch], data["junctions"][batch], data["arrows"][batch])
                val += loss.item() * len(batch)
                for key, value in each.items():
                    parts[key] += value * len(batch)
        row = {
            "epoch": epoch,
            "train": train_loss / len(train_index),
            "val": val / len(val_index),
            **{f"val_{k}": v / len(val_index) for k, v in parts.items()},
            "minutes": (time.time() - start) / 60,
        }
        log.append(row)
        print(json.dumps(row), flush=True)
        if row["val"] < best:
            best = row["val"]
            state = {k: v for k, v in model.state_dict().items() if not k.startswith("backbone.")}
            torch.save({"heads": state, "epoch": epoch}, args.out / "heads.pt")
        (args.out / "train_log.json").write_text(json.dumps(log, indent=1))


def head_outputs(model: Heads, inputs: torch.Tensor, index: np.ndarray, batch: int = 64) -> tuple[np.ndarray, ...]:
    """Run the heads on some analyses and return bands, centerline probability, junction probability and arrows."""
    outs: list[list[np.ndarray]] = [[], [], [], []]
    with torch.no_grad():
        for chunk in torch.from_numpy(index).split(batch):
            bands, centre, junction, arrow = model(inputs[chunk])
            for store, value in zip(outs, (bands, centre.sigmoid(), junction.sigmoid(), arrow), strict=True):
                store.append(value.cpu().numpy())
    return tuple(np.concatenate(o) for o in outs)


def drawings_for(
    outputs: tuple[np.ndarray, ...], centre_threshold: float, junction_threshold: float
) -> list[line_scoring.Drawing]:
    """Trace the head outputs of many analyses into lines."""
    bands, centre, junction, arrow = outputs
    return [
        grid_trace.trace(c, j, a, b, FINE_LAT, FINE_LON, centre_threshold, junction_threshold)
        for b, c, j, a in zip(bands, centre, junction, arrow, strict=True)
    ]


def evaluate(args: argparse.Namespace) -> None:
    """Score the grid heads on the test year next to the methods the prototype saved, at two pairs of distances."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    data = load_split(args, device)
    backbone, _ = load_model(args.backbone)
    model = Heads(backbone).to(device)
    loaded = model.load_state_dict(torch.load(args.out / "heads.pt", map_location=device)["heads"], strict=False)
    assert not loaded.unexpected_keys and all(k.startswith("backbone.") for k in loaded.missing_keys), loaded
    model.eval()
    saved = pickle.loads((args.backbone / "drawings.pkl").read_bytes())
    bulletins = load_bulletins(args.csb, [VAL_YEAR, TEST_YEAR])

    def analyst(index: np.ndarray) -> list[list]:
        return [analyst_fronts(bulletins[t]) for t in data["times"][index].astype("datetime64[m]")]

    val_index = np.flatnonzero(data["years"] == VAL_YEAR)[::8][: args.limit]
    val_out, val_analyst = head_outputs(model, data["inputs"], val_index), analyst(val_index)
    tuning = {}
    for centre_t in (0.05, 0.1, 0.2, 0.3, 0.4, 0.5):
        for junction_t in (0.1, 0.3, 0.5, 0.7):
            drawn = drawings_for(val_out, centre_t, junction_t)
            tuning[f"{centre_t}_{junction_t}"] = score_all(val_analyst, drawn, 25.0)["line_f1"]
    best = max(tuning, key=lambda k: tuning[k])
    centre_t, junction_t = (float(x) for x in best.split("_"))
    test_index = np.flatnonzero(data["years"] == TEST_YEAR)[: args.limit]
    assert (saved["times"][: len(test_index)] == data["times"][test_index]).all()
    test_out = head_outputs(model, data["inputs"], test_index)
    drawn = drawings_for(test_out, centre_t, junction_t)
    saved["grid_heads"] = drawn
    (args.out / "drawings.pkl").write_bytes(pickle.dumps(saved))
    result = {"thresholds": {"centre": centre_t, "junction": junction_t}, "tuning_line_f1": tuning, "scores": {}}
    for match_km, junction_km in ((100.0, 150.0), (50.0, 75.0)):
        analysts = saved["analyst"][: len(drawn)]
        result["scores"][f"{match_km:.0f}_{junction_km:.0f}"] = {
            "grid_heads": score_all(analysts, drawn, 25.0, match_km, junction_km),
            "bands_plus_rules": score_all(
                analysts, saved["bands_plus_rules"][: len(drawn)], 25.0, match_km, junction_km
            ),
            "line_decoder": score_all(analysts, saved["line_decoder"][: len(drawn)], 100.0, match_km, junction_km),
        }
    (args.out / "metrics.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


def main() -> None:
    """Parse the command line and run one stage."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["targets", "train", "evaluate"])
    parser.add_argument("--csb", type=pathlib.Path)
    parser.add_argument("--work", type=pathlib.Path, required=True)
    parser.add_argument("--targets", type=pathlib.Path)
    parser.add_argument("--backbone", type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path, required=True)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--epochs", type=int, default=12)
    parser.add_argument("--batch", type=int, default=64)
    parser.add_argument("--lr", type=float, default=2e-3)
    parser.add_argument("--limit", type=int, default=None, help="Use only this many analyses of each split")
    args = parser.parse_args()
    {"targets": targets, "train": train, "evaluate": evaluate}[args.stage](args)


if __name__ == "__main__":
    main()
