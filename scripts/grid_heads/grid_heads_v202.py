"""Train and score three grid heads (centerline, junction map, symbol-side arrows) on the frozen FrontFinder v2.0.2.

Run on OSCER through the pixi ``schooner`` environment, see ``docs/grid-heads-oscer.md``. Stages, in order:

    check    Load v2.0.2, read a few inputs, and test the 27-channel recipe against the model's own rescaling.
    targets  Draw centerline, junction and arrow targets from the analyst XML files on the 0.25 degree grid.
    train    Train the heads. The v2.0.2 network stays frozen.
    evaluate Trace the heads into lines and score them on the test year, next to the rule step on v2.0.2's own bands.

Every stage reads one YAML config (``configs/grid_heads_v202.yaml``) and writes to its ``out_dir``.
"""

import argparse
import concurrent.futures
import json
import logging
import os
import pathlib
import pickle
import sys
import time

import numpy as np
import xarray as xr
import yaml

from fronts import grid_heads_v202 as gh
from fronts import grid_targets, grid_trace, line_scoring, utils
from fronts.data import inputs, pgen
from fronts.data.csb import FrontLine

logger = logging.getLogger(__name__)
ARROW_SCALE = 127
JUNCTION_RADIUS_KM = 100.0
DISTANCES = ((50.0, 75.0), (100.0, 150.0))


def open_inputs(cfg: dict) -> xr.Dataset:
    """Open the ERA5 store on the training grid: the six levels and the CONUS box."""
    store = cfg["inputs"]
    ds = utils.open_readonly_icechunk_store(
        store["store_path"], store["branch_name"], store.get("group_name"), chunks=None
    )
    ds = utils.select_pressure_levels(utils.unwrap_longitude(ds), list(gh.LEVELS))
    return utils.select_spatial_domain(ds, utils.BoundingBox(*cfg["coordinates"]))


def read_inputs(ds: xr.Dataset, times: np.ndarray) -> np.ndarray:
    """Read the 27 input channels at some times, shape (time, latitude, longitude, channel)."""
    variables = [*gh.LEVEL_VARIABLES, *gh.SINGLE_VARIABLES]
    return inputs.inputs_ds_to_dataarray(ds.sel(time=times), variables).values


def split_times(cfg: dict, times: np.ndarray) -> dict[str, np.ndarray]:
    """Return the indexes of the train, validation and test times, by calendar year."""
    years = times.astype("datetime64[Y]").astype(int) + 1970
    return {
        "train": np.flatnonzero(~np.isin(years, [cfg["val_year"], cfg["test_year"]])),
        "val": np.flatnonzero(years == cfg["val_year"]),
        "test": np.flatnonzero(years == cfg["test_year"]),
    }


def analyst_fronts(path: pathlib.Path) -> list[FrontLine]:
    """Read the fronts of one analyst XML file."""
    return grid_targets.drawn([f.front for f in pgen.read_fronts(path)])


def front_targets(job: tuple[list[FrontLine], np.ndarray, np.ndarray]) -> tuple[np.ndarray, ...]:
    """Build the three targets of one analysis, channel last, as small integers. Runs in a worker process."""
    fronts, lat, lon = job
    centre = grid_targets.centerline(fronts, lat, lon).astype(np.uint8)
    junctions = grid_targets.junction_map(fronts, lat, lon, JUNCTION_RADIUS_KM).astype(np.uint8).transpose(1, 2, 0)
    arrows = np.rint(grid_targets.side_arrows(fronts, lat, lon) * ARROW_SCALE).astype(np.int8).transpose(1, 2, 0)
    return centre, junctions, arrows


def label_times(cfg: dict) -> dict[np.datetime64, pathlib.Path]:
    """Map each valid time (to the hour) to its analyst XML file."""
    files = {}
    for path in sorted(pathlib.Path(cfg["labels_xml_dir"]).rglob("*.xml")):
        try:
            files[pgen.valid_time(path.name)] = path
        except ValueError:
            continue
    return files


def check(cfg: dict, args: argparse.Namespace) -> None:
    """Load the model and test the input recipe on a few real times from each split."""
    import keras

    from fronts.model import SharedTargetModel

    model = keras.models.load_model(
        cfg["model_path"], compile=False, custom_objects={"SharedTargetModel": SharedTargetModel}
    )
    logger.info("keras %s, model input %s, outputs %s", keras.__version__, model.input_shape, len(model.outputs))
    norm = model.get_layer(gh.NORMALIZATION_LAYER)
    scale, offset = (np.asarray(w) for w in (norm.scale, norm.offset))
    ds = open_inputs(cfg)
    times = ds.time.values[ds.time.dt.hour.isin([0, 6, 12, 18]).values]
    pick = np.concatenate(
        [times[times.astype("datetime64[Y]").astype(int) + 1970 == y][::400][:4] for y in (2008, 2014, 2019)]
    )
    x = read_inputs(ds, pick)
    ranges = gh.check_normalization(x, scale, offset)
    logger.info("recipe ok on %d times, grid %s, rescaled ranges:\n%s", len(pick), x.shape[1:3], ranges.round(2))
    probs = model.predict(x[:2], verbose=0)[0]
    logger.info("output %s, class probabilities sum to %.3f", probs.shape, float(probs[0, 0, 0].sum()))


def targets(cfg: dict, args: argparse.Namespace) -> None:
    """Draw the three targets for every 6-hourly time that has both inputs and an analyst file."""
    out = pathlib.Path(cfg["out_dir"])
    out.mkdir(parents=True, exist_ok=True)
    ds = open_inputs(cfg)
    files = label_times(cfg)
    times = np.array([t for t in ds.time.values.astype("datetime64[h]") if t in files and t.astype(int) % 6 == 0])
    logger.info("%d analyses with inputs and labels", len(times))
    lat, lon = ds.latitude.values, ds.longitude.values
    jobs = [(analyst_fronts(files[t]), lat, lon) for t in times]
    with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(front_targets, jobs, chunksize=16))
    np.save(out / "times.npy", times)
    for name, k in (("centre", 0), ("junctions", 1), ("arrows", 2)):
        np.save(out / f"{name}.npy", np.stack([r[k] for r in results]))


def build_model(cfg: dict):
    """Return the head model: the frozen v2.0.2 network plus three small convolution heads."""
    import keras
    from keras import layers

    from fronts.model import SharedTargetModel

    backbone = keras.models.load_model(
        cfg["model_path"], compile=False, custom_objects={"SharedTargetModel": SharedTargetModel}
    )
    backbone.trainable = False
    frozen = keras.Model(
        backbone.input, [backbone.get_layer(gh.FEATURE_LAYER).output, backbone.get_layer(gh.BAND_LAYER).output]
    )
    x_in = keras.Input((None, None, len(gh.channel_names())))
    features, probs = frozen(x_in, training=False)
    shared = layers.Conv2D(64, 3, padding="same", activation="gelu")(layers.Concatenate()([features, probs]))

    def head(out: int, name: str, activation: str | None = None):
        y = layers.Conv2D(64, 3, padding="same", activation="gelu")(shared)
        y = layers.Conv2D(64, 3, padding="same", activation="gelu")(y)
        return layers.Conv2D(out, 1, activation=activation, name=name)(y)

    arrows = layers.UnitNormalization(axis=-1, name="arrow")(head(2, "arrow_raw"))
    return keras.Model(x_in, [head(1, "centre"), head(3, "junction"), arrows, probs])


def losses(outputs: list, centre, junctions, arrows):
    """Return the summed loss of the three heads. Centerline and junctions are sparse, so lines are weighted up."""
    import tensorflow as tf

    centre_logit, junction_logit, arrow = outputs[:3]
    centre = tf.cast(centre, tf.float32)[..., None]
    junctions = tf.cast(junctions, tf.float32)
    arrows = tf.cast(arrows, tf.float32) / ARROW_SCALE
    c = tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(centre, centre_logit, 20.0))
    j = tf.reduce_mean(tf.nn.weighted_cross_entropy_with_logits(junctions, junction_logit, 50.0))
    on_line = tf.squeeze(centre, -1) > 0
    angle = 1.0 - tf.reduce_sum(arrow * arrows, axis=-1)
    a = tf.reduce_sum(tf.where(on_line, angle, 0.0)) / tf.maximum(tf.reduce_sum(tf.cast(on_line, tf.float32)), 1.0)
    return c + j + a


def batches(ds: xr.Dataset, times: np.ndarray, index: np.ndarray, batch: int, shuffle_seed: int | None):
    """Yield (indexes, inputs) for batches of analyses, reading the next batch in the background."""
    order = np.random.default_rng(shuffle_seed).permutation(index) if shuffle_seed is not None else index
    chunks = [order[i : i + batch] for i in range(0, len(order), batch)]
    with concurrent.futures.ThreadPoolExecutor(2) as pool:
        pending = [pool.submit(read_inputs, ds, times[c]) for c in chunks[:2]]
        for k, chunk in enumerate(chunks):
            x = pending[k].result()
            if k + 2 < len(chunks):
                pending.append(pool.submit(read_inputs, ds, times[chunks[k + 2]]))
            yield chunk, x


def train(cfg: dict, args: argparse.Namespace) -> None:
    """Train the heads for ``epochs`` epochs and keep the weights with the lowest validation loss."""
    import tensorflow as tf

    out = pathlib.Path(cfg["out_dir"])
    times = np.load(out / "times.npy")
    data = {k: np.load(out / f"{k}.npy", mmap_mode="r") for k in ("centre", "junctions", "arrows")}
    split = split_times(cfg, times)
    ds = open_inputs(cfg)
    model = build_model(cfg)
    optimizer = tf.keras.optimizers.AdamW(cfg["learning_rate"], weight_decay=1e-4, global_clipnorm=1.0)
    trainable = model.trainable_variables

    @tf.function
    def step(x, c, j, a):
        with tf.GradientTape() as tape:
            loss = losses(model(x, training=False), c, j, a)
        optimizer.apply_gradients(zip(tape.gradient(loss, trainable), trainable, strict=True))
        return loss

    @tf.function
    def evaluate_step(x, c, j, a):
        return losses(model(x, training=False), c, j, a)

    def targets_of(chunk: np.ndarray) -> tuple[np.ndarray, ...]:
        return tuple(np.stack([data[k][i] for i in chunk]) for k in ("centre", "junctions", "arrows"))

    best, log, start = float("inf"), [], time.time()
    for epoch in range(cfg["epochs"]):
        total = 0.0
        for chunk, x in batches(ds, times, split["train"], cfg["batch_size"], epoch):
            total += float(step(x, *targets_of(chunk))) * len(chunk)
        val = 0.0
        for chunk, x in batches(ds, times, split["val"], cfg["batch_size"], None):
            val += float(evaluate_step(x, *targets_of(chunk))) * len(chunk)
        row = {
            "epoch": epoch,
            "train": total / len(split["train"]),
            "val": val / len(split["val"]),
            "minutes": (time.time() - start) / 60,
        }
        log.append(row)
        logger.info(json.dumps(row))
        if row["val"] < best:
            best = row["val"]
            model.save_weights(out / "heads.weights.h5")
        (out / "train_log.json").write_text(json.dumps(log, indent=1))


def predict(model, ds: xr.Dataset, times: np.ndarray, index: np.ndarray, batch: int) -> tuple[np.ndarray, ...]:
    """Run the head model on some analyses. Returns bands (type, lat, lon), centerline, junctions, arrows, fields."""
    bands, centre, junction, arrow, fields = [], [], [], [], []
    for _, x in batches(ds, times, index, batch, None):
        c, j, a, probs = (np.asarray(o) for o in model(x, training=False))
        sigmoid = lambda z: 1.0 / (1.0 + np.exp(-z))  # noqa: E731
        bands.append(probs[..., gh.FRONT_CLASSES].transpose(0, 3, 1, 2))
        centre.append(sigmoid(c[..., 0]))
        junction.append(sigmoid(j).transpose(0, 3, 1, 2))
        arrow.append(a.transpose(0, 3, 1, 2))
        fields.append(x[..., [gh.channel_index(v, 850) for v in gh.LEVEL_VARIABLES[:3]]].transpose(0, 3, 1, 2))
    return tuple(np.concatenate(p) for p in (bands, centre, junction, arrow, fields))


def rule_drawing(job: tuple) -> line_scoring.Drawing:
    """Run the rule-based spline step of frontfinder-app on one analysis of v2.0.2 bands. Runs in a worker process."""
    splines_dir, bands, fields, lat, lon, threshold = job
    sys.path.insert(0, splines_dir)
    import splines  # pyrefly: ignore[missing-import]

    coords = {"latitude": lat, "longitude": lon}
    dataset = xr.Dataset(
        {t: (("latitude", "longitude"), bands[k]) for k, t in enumerate(line_scoring.TYPES)}, coords=coords
    )
    arrays = [xr.DataArray(f, dims=("latitude", "longitude"), coords=coords) for f in fields]
    boundaries = splines.extract_fronts(dataset, splines.SplineConfig(threshold=threshold), *arrays, previous=None)
    sections = [s for b in boundaries for line in b.lines for s in line]
    return line_scoring.Drawing(
        [FrontLine(s.front_type, s.lon, s.lat) for s in sections],
        [s.symbol_side for s in sections],
        [
            (np.concatenate([s.lon for s in ln]), np.concatenate([s.lat for s in ln]))
            for b in boundaries
            for ln in b.lines
        ],
    )


def evaluate(cfg: dict, args: argparse.Namespace) -> None:
    """Score the heads and the rule step on v2.0.2's bands. Thresholds are tuned on the validation year."""
    out = pathlib.Path(cfg["out_dir"])
    times = np.load(out / "times.npy")
    split = split_times(cfg, times)
    files = label_times(cfg)
    ds = open_inputs(cfg)
    lat, lon = ds.latitude.values, ds.longitude.values
    model = build_model(cfg)
    model.load_weights(out / "heads.weights.h5")

    def analyst(index: np.ndarray) -> list[list[FrontLine]]:
        return [analyst_fronts(files[t]) for t in times[index]]

    def trace_all(outs: tuple, centre_t: float, junction_t: float) -> list[line_scoring.Drawing]:
        bands, centre, junction, arrow, _ = outs
        return [
            grid_trace.trace(c, j, a, b, lat, lon, centre_t, junction_t)
            for b, c, j, a in zip(bands, centre, junction, arrow, strict=True)
        ]

    def rule_all(outs: tuple, threshold: float) -> list[line_scoring.Drawing]:
        jobs = [(cfg["splines_dir"], b, f, lat, lon, threshold) for b, f in zip(outs[0], outs[4], strict=True)]
        with concurrent.futures.ProcessPoolExecutor(args.workers) as pool:
            return list(pool.map(rule_drawing, jobs, chunksize=4))

    val_index = split["val"][::8]
    val_out, val_analyst = predict(model, ds, times, val_index, cfg["batch_size"]), analyst(val_index)
    grid = [(c, j) for c in (0.3, 0.4, 0.5, 0.6) for j in (0.3, 0.4, 0.5, 0.6)]
    heads_f1 = {
        f"{c}_{j}": gh.summarize(val_analyst, trace_all(val_out, c, j), 25.0, 100.0, 150.0)["line_f1"] for c, j in grid
    }
    rules_f1 = {
        t: gh.summarize(val_analyst, rule_all(val_out, t), 25.0, 100.0, 150.0)["line_f1"]
        for t in (0.3, 0.4, 0.5, 0.6, 0.7)
    }
    centre_t, junction_t = (float(v) for v in max(heads_f1, key=lambda k: heads_f1[k]).split("_"))
    rule_t = max(rules_f1, key=lambda k: rules_f1[k])
    test_out, test_analyst = predict(model, ds, times, split["test"], cfg["batch_size"]), analyst(split["test"])
    drawings = {"grid_heads": trace_all(test_out, centre_t, junction_t), "bands_plus_rules": rule_all(test_out, rule_t)}
    (out / "drawings.pkl").write_bytes(
        pickle.dumps({"times": times[split["test"]], "analyst": test_analyst, **drawings})
    )
    result = {
        "model": cfg["model_path"],
        "analyses": len(split["test"]),
        "thresholds": {"centre": centre_t, "junction": junction_t, "rules": rule_t},
        "tuning_line_f1": {"grid_heads": heads_f1, "bands_plus_rules": rules_f1},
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
    parser.add_argument("--workers", type=int, default=int(os.environ.get("SLURM_CPUS_PER_TASK", "8")))
    args = parser.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    cfg = yaml.safe_load(args.config.read_text())
    {"check": check, "targets": targets, "train": train, "evaluate": evaluate}[args.stage](cfg, args)


if __name__ == "__main__":
    main()
