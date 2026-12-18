"""Train and score three grid heads (centerline, junction map, symbol-side arrows) on the frozen FrontFinder v2.0.2.

The script uses Keras 3 and runs on any backend (JAX on the Spark, TensorFlow on OSCER). It reads one YAML config
(``configs/grid_heads_v202_spark.yaml`` or ``configs/grid_heads_v202.yaml``). Stages, in order:

    check    Load v2.0.2, read a few inputs, and test the 27-channel recipe against the model's own rescaling.
    targets  Draw centerline, junction and arrow targets from the analyst lines on the 0.25 degree grid.
    train    Train the heads. The v2.0.2 network stays frozen.
    evaluate Trace the heads into lines and score them on the test year, next to the rule step on v2.0.2's own bands.

Inputs come from ``.npy`` files (``source: npy``, the Spark) or from the icechunk store of the fronts training
(``source: icechunk``, OSCER). Labels come from raw WPC bulletins (``labels.kind: csb``) or analyst XML files
(``labels.kind: xml``).
"""

import argparse
import concurrent.futures
import json
import logging
import math
import os
import pathlib
import pickle
import sys
import time
from collections.abc import Callable
from typing import Any

import numpy as np
import xarray as xr
import yaml

from fronts import grid_heads_v202 as gh
from fronts import grid_targets, grid_trace, line_scoring
from fronts.data import pgen
from fronts.data.csb import FrontLine

logger = logging.getLogger(__name__)
JUNCTION_RADIUS_KM = 100.0
DISTANCES = ((50.0, 75.0), (100.0, 150.0))
SPLITS = ("train", "val", "test")


def grid(cfg: dict) -> tuple[np.ndarray, np.ndarray]:
    """Return the latitudes and longitudes of the CONUS grid: 0.25 degrees, ascending, longitude in 0 to 360."""
    lat_min, lat_max, lon_min, lon_max = cfg["coordinates"]
    return np.arange(lat_min, lat_max + 0.01, 0.25), np.arange(lon_min, lon_max + 0.01, 0.25)


def split_times(cfg: dict) -> dict[str, np.ndarray]:
    """Return the times of the train, validation and test splits."""
    if cfg["source"] == "npy":
        return {s: np.load(pathlib.Path(cfg["npy_dir"]) / f"times_{s}.npy").astype("datetime64[h]") for s in SPLITS}
    ds = open_icechunk(cfg)
    times = np.array(sorted(set(ds.time.values.astype("datetime64[h]")) & set(label_files(cfg))))
    times = times[times.astype(int) % 6 == 0]
    years = times.astype("datetime64[Y]").astype(int) + 1970
    return {
        "train": times[~np.isin(years, [cfg["val_year"], cfg["test_year"]])],
        "val": times[years == cfg["val_year"]],
        "test": times[years == cfg["test_year"]],
    }


def open_icechunk(cfg: dict) -> xr.Dataset:
    """Open the ERA5 store of the fronts training on the six levels and the CONUS box."""
    from fronts import utils

    store = cfg["inputs"]
    ds = utils.open_readonly_icechunk_store(
        store["store_path"], store["branch_name"], store.get("group_name"), chunks=None
    )
    ds = utils.select_pressure_levels(utils.unwrap_longitude(ds), list(gh.LEVELS))
    return utils.select_spatial_domain(ds, utils.BoundingBox(*cfg["coordinates"]))


def inputs_reader(cfg: dict) -> Callable[[np.ndarray], np.ndarray]:
    """Return a function that reads the 27 input channels at some times, shape (time, lat, lon, channel)."""
    if cfg["source"] == "npy":
        rows = {}
        for s in SPLITS:
            times = np.load(pathlib.Path(cfg["npy_dir"]) / f"times_{s}.npy").astype("datetime64[h]")
            array = np.load(pathlib.Path(cfg["npy_dir"]) / f"inputs_{s}.npy", mmap_mode="r")
            rows.update({t: (array, i) for i, t in enumerate(times)})
        return lambda times: np.stack([rows[t][0][rows[t][1]] for t in times.astype("datetime64[h]")])
    from fronts.data import inputs

    ds = open_icechunk(cfg)
    variables = [*gh.LEVEL_VARIABLES, *gh.SINGLE_VARIABLES]
    return lambda times: inputs.inputs_ds_to_dataarray(ds.sel(time=times), variables).values


def label_files(cfg: dict) -> dict[np.datetime64, pathlib.Path]:
    """Map each valid time to its analyst XML file."""
    files = {}
    for path in sorted(pathlib.Path(cfg["labels"]["path"]).rglob("*.xml")):
        try:
            files[np.datetime64(pgen.valid_time(path.name), "h")] = path
        except ValueError:
            continue
    return files


def fronts_reader(cfg: dict, times: np.ndarray) -> Callable[[np.datetime64], list[FrontLine]]:
    """Return a function that gives the analyst's fronts (four types, with length) at a time."""
    if cfg["labels"]["kind"] == "xml":
        files = label_files(cfg)
        return lambda t: grid_targets.drawn([f.front for f in pgen.read_fronts(files[t])])
    sys.path.insert(0, str(pathlib.Path(__file__).parent.parent / "spline_head"))
    from label_check import load_bulletins  # pyrefly: ignore[missing-import]

    years = sorted({int(y) + 1970 for y in times.astype("datetime64[Y]").astype(int)})
    bulletins = load_bulletins(pathlib.Path(cfg["labels"]["path"]), years)
    return lambda t: grid_targets.drawn(bulletins[t.astype("datetime64[m]")].fronts)


def front_targets(job: tuple[list[FrontLine], np.ndarray, np.ndarray]) -> tuple[np.ndarray, ...]:
    """Build the three targets of one analysis, channel last, as small integers. Runs in a worker process."""
    fronts, lat, lon = job
    centre = grid_targets.centerline(fronts, lat, lon).astype(np.uint8)[..., None]
    junctions = grid_targets.junction_map(fronts, lat, lon, JUNCTION_RADIUS_KM).astype(np.uint8).transpose(1, 2, 0)
    arrows = np.rint(grid_targets.side_arrows(fronts, lat, lon) * gh.ARROW_SCALE).astype(np.int8).transpose(1, 2, 0)
    return centre, junctions, arrows


def check(cfg: dict, args: argparse.Namespace) -> None:
    """Load the model and test the input recipe on a few real times from each split."""
    import keras

    model = gh.load_v202(cfg["model_path"])
    logger.info("keras %s on %s, model input %s", keras.__version__, keras.backend.backend(), model.input_shape)
    norm = model.get_layer(gh.NORMALIZATION_LAYER)
    scale, offset = (np.asarray(w) for w in (norm.scale, norm.offset))
    read = inputs_reader(cfg)
    times = split_times(cfg)
    pick = np.concatenate([t[:: max(len(t) // 4, 1)][:4] for t in times.values()])
    x = read(pick)
    ranges = gh.check_normalization(x, scale, offset)
    logger.info("recipe ok on %d times, grid %s, rescaled ranges:\n%s", len(pick), x.shape[1:3], ranges.round(2))
    probs = np.asarray(gh.north_first(model).predict(x[:2], verbose=0)[0])
    logger.info("output %s, class probabilities sum to %.3f", probs.shape, float(probs[0, 0, 0].sum()))


def targets(cfg: dict, args: argparse.Namespace) -> None:
    """Draw the three targets of every analysis of every split."""
    out = pathlib.Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    lat, lon = grid(cfg)
    times = split_times(cfg)
    read_fronts = fronts_reader(cfg, np.concatenate(list(times.values())))
    with concurrent.futures.ProcessPoolExecutor(args.workers, initializer=os.nice, initargs=(19,)) as pool:
        for name, split in times.items():
            jobs = [(read_fronts(t), lat, lon) for t in split]
            results = list(pool.map(front_targets, jobs, chunksize=16))
            np.save(out / f"times_{name}.npy", split)
            for key, k in (("centre", 0), ("junctions", 1), ("arrows", 2)):
                np.save(out / f"{key}_{name}.npy", np.stack([r[k] for r in results]))
            logger.info("%s: %d analyses", name, len(split))


def train(cfg: dict, args: argparse.Namespace) -> None:
    """Train the heads for ``epochs`` epochs and keep the weights with the lowest validation loss."""
    import keras

    out = pathlib.Path(cfg["out_dir"])
    read = inputs_reader(cfg)
    _, trainable = gh.build_model(cfg["model_path"])
    trainable.compile(
        optimizer=keras.optimizers.AdamW(cfg["learning_rate"], weight_decay=1e-4, global_clipnorm=1.0),
        loss={"centre": gh.centre_loss, "junction": gh.junction_loss, "arrow": gh.arrow_loss},
    )

    class Batches(keras.utils.PyDataset):
        """Batches of inputs and targets of one split. Reshuffled after every epoch."""

        def __init__(self, split: str, shuffle: bool) -> None:
            super().__init__(workers=2, use_multiprocessing=False, max_queue_size=4)
            self.times = np.load(out / f"times_{split}.npy")
            self.data = {k: np.load(out / f"{k}_{split}.npy", mmap_mode="r") for k in ("centre", "junctions", "arrows")}
            self.shuffle, self.order, self.epoch = shuffle, np.arange(len(self.times)), 0
            self.on_epoch_end()

        def __len__(self) -> int:
            return math.ceil(len(self.times) / cfg["batch_size"])

        def __getitem__(self, i: int) -> tuple[np.ndarray, dict[str, np.ndarray]]:
            rows = np.sort(self.order[i * cfg["batch_size"] : (i + 1) * cfg["batch_size"]])
            y = {
                "centre": np.stack([self.data["centre"][r] for r in rows]),
                "junction": np.stack([self.data["junctions"][r] for r in rows]),
                "arrow": np.stack([self.data["arrows"][r] for r in rows]),
            }
            return read(self.times[rows]), y

        def on_epoch_end(self) -> None:
            if self.shuffle:
                self.order = np.random.default_rng(self.epoch).permutation(len(self.times))
            self.epoch += 1

    callbacks = [
        keras.callbacks.ModelCheckpoint(
            out / "heads.weights.h5", monitor="val_loss", save_best_only=True, save_weights_only=True
        ),
        keras.callbacks.CSVLogger(out / "train_log.csv"),
    ]
    start = time.time()
    history = trainable.fit(
        Batches("train", True),
        validation_data=Batches("val", False),
        epochs=cfg["epochs"],
        callbacks=callbacks,
        verbose=2,
    )
    (out / "train_log.json").write_text(
        json.dumps({**history.history, "minutes": (time.time() - start) / 60}, indent=1)
    )


def predict(
    model: Any, read: Callable[[np.ndarray], np.ndarray], times: np.ndarray, batch: int
) -> tuple[np.ndarray, ...]:
    """Run the head model. Returns bands (type, lat, lon), centerline, junction and arrow maps, and 850 hPa fields."""
    bands, centre, junction, arrow, fields = [], [], [], [], []
    for i in range(0, len(times), batch):
        x = read(times[i : i + batch])
        c, j, a, probs = (np.asarray(o) for o in model(x, training=False))
        bands.append(probs[..., gh.FRONT_CLASSES].transpose(0, 3, 1, 2))
        centre.append(1.0 / (1.0 + np.exp(-c[..., 0])))
        junction.append((1.0 / (1.0 + np.exp(-j))).transpose(0, 3, 1, 2))
        arrow.append(a.transpose(0, 3, 1, 2))
        fields.append(x[..., [gh.channel_index(v, 850) for v in gh.LEVEL_VARIABLES[:3]]].transpose(0, 3, 1, 2))
    return tuple(np.concatenate(p) for p in (bands, centre, junction, arrow, fields))


def trace_drawings(
    outs: tuple, lat: np.ndarray, lon: np.ndarray, centre_t: float, junction_t: float, min_cells: int
) -> list[line_scoring.Drawing]:
    """Trace the lines of the heads (``predict`` output) at one pair of thresholds."""
    bands, centre, junction, arrow, _ = outs
    return [
        grid_trace.trace(c, j, a, b, lat, lon, centre_t, junction_t, min_cells=min_cells)
        for b, c, j, a in zip(bands, centre, junction, arrow, strict=True)
    ]


def rule_drawings(
    splines_dir: str, outs: tuple, lat: np.ndarray, lon: np.ndarray, threshold: float, workers: int
) -> list[line_scoring.Drawing]:
    """Run the rule step of frontfinder-app on the v2.0.2 bands in ``predict`` output."""
    jobs = [(splines_dir, b, f, lat, lon, threshold) for b, f in zip(outs[0], outs[4], strict=True)]
    with concurrent.futures.ProcessPoolExecutor(workers, initializer=os.nice, initargs=(19,)) as pool:
        return list(pool.map(gh.rule_drawing, jobs, chunksize=4))


def evaluate(cfg: dict, args: argparse.Namespace) -> None:
    """Score the heads and the rule step on v2.0.2's bands. Thresholds are tuned on the validation year."""
    out = pathlib.Path(cfg["out_dir"])
    lat, lon = grid(cfg)
    read = inputs_reader(cfg)
    full, trainable = gh.build_model(cfg["model_path"])
    trainable.load_weights(out / "heads.weights.h5")
    times = {s: np.load(out / f"times_{s}.npy") for s in ("val", "test")}
    read_fronts = fronts_reader(cfg, np.concatenate(list(times.values())))

    def trace_all(outs: tuple, centre_t: float, junction_t: float) -> list[line_scoring.Drawing]:
        return trace_drawings(outs, lat, lon, centre_t, junction_t, cfg.get("min_cells", 4))

    def rule_all(outs: tuple, threshold: float) -> list[line_scoring.Drawing]:
        return rule_drawings(cfg["splines_dir"], outs, lat, lon, threshold, args.workers)

    val = times["val"][:: cfg.get("val_stride", 4)]
    val_out, val_analyst = predict(full, read, val, cfg["batch_size"]), [read_fronts(t) for t in val]
    grid_f1 = {
        f"{c}_{j}": gh.summarize(val_analyst, trace_all(val_out, c, j), 25.0, 100.0, 150.0)["line_f1"]
        for c in (0.1, 0.2, 0.3, 0.4, 0.5)
        for j in (0.1, 0.3, 0.5, 0.7, 0.85)
    }
    rule_f1 = {
        t: gh.summarize(val_analyst, rule_all(val_out, t), 25.0, 100.0, 150.0)["line_f1"]
        for t in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2)
    }
    centre_t, junction_t = (float(v) for v in max(grid_f1, key=lambda k: grid_f1[k]).split("_"))
    rule_t = max(rule_f1, key=lambda k: rule_f1[k])
    test_out = predict(full, read, times["test"], cfg["batch_size"])
    test_analyst = [read_fronts(t) for t in times["test"]]
    drawings = {"grid_heads": trace_all(test_out, centre_t, junction_t), "bands_plus_rules": rule_all(test_out, rule_t)}
    saved = {"times": times["test"], "analyst": test_analyst, **drawings}
    (out / "drawings.pkl").write_bytes(pickle.dumps(saved))
    result = {
        "model": cfg["model_path"],
        "analyses": len(times["test"]),
        "thresholds": {"centre": centre_t, "junction": junction_t, "rules": rule_t},
        "tuning_line_f1": {"grid_heads": grid_f1, "bands_plus_rules": rule_f1},
        "scores": {
            f"{m:.0f}_{j:.0f}": {k: gh.summarize(test_analyst, d, 25.0, m, j) for k, d in drawings.items()}
            for m, j in DISTANCES
        },
    }
    (out / "metrics.json").write_text(json.dumps(result, indent=2))
    logger.info(json.dumps(result, indent=2))


def main() -> None:
    """Run one stage."""
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["check", "targets", "train", "evaluate"])
    parser.add_argument("--config", type=pathlib.Path, default=pathlib.Path("configs/grid_heads_v202.yaml"))
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "4")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(args.config.read_text())
    {"check": check, "targets": targets, "train": train, "evaluate": evaluate}[args.stage](cfg, args)


if __name__ == "__main__":
    main()
