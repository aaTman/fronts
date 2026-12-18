"""Grid heads on the frozen FrontFinder v2.0.2 network: input recipe, head model, rule baseline, and scores.

The v2.0.2 network (a Keras UNet3+, 2D) takes 27 channels on the 0.25 degree CONUS grid and rescales them inside
its first layer. The recipe below was read off that layer's scale and offset (see ``docs/grid-heads-oscer.md``) and
``check_normalization`` tests it on real inputs before anything is trained.
"""

import collections
import sys
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
import xarray as xr

from fronts import line_scoring
from fronts.data.csb import FrontLine

LEVELS = (1000, 925, 850, 700, 500, 300)
LEVEL_VARIABLES = (
    "equivalent_potential_temperature",
    "u_component_of_wind",
    "v_component_of_wind",
    "specific_humidity",
)
SINGLE_VARIABLES = ("10m_u_component_of_wind", "10m_v_component_of_wind", "geopotential_at_surface")
FEATURE_LAYER = "De1_gelu_2"
BAND_LAYER = "sup1_softmax"
NORMALIZATION_LAYER = "input_normalization"
# v2.0.2 classes: background, then these (index 1 to 4). Dryline and troughs are not scored.
FRONT_CLASSES = slice(1, 5)
ARROW_SCALE = 127


def channel_names() -> list[str]:
    """Return the 27 input channel names in the order the model reads them.

    Pressure-level channels come first, level outer and variable inner, then the single-level fields. This is the
    order of ``fronts.data.inputs.inputs_ds_to_dataarray``.
    """
    return [f"{v}_{level}" for level in LEVELS for v in LEVEL_VARIABLES] + list(SINGLE_VARIABLES)


def channel_index(variable: str, level: int) -> int:
    """Return the channel of a pressure-level variable at a level."""
    return channel_names().index(f"{variable}_{level}")


def check_normalization(x: np.ndarray, scale: np.ndarray, offset: np.ndarray, tolerance: float = 0.05) -> np.ndarray:
    """Test that raw inputs land in 0 to 1 after the model's own rescaling.

    Args:
        x: Raw inputs, channel last.
        scale: Scale of the model's rescaling layer, one value per channel.
        offset: Offset of the model's rescaling layer.
        tolerance: How far outside 0 to 1 a value may fall. Test years can run a little past the training range.

    Returns:
        Rescaled minimum and maximum of each channel, shape (channel, 2).

    Raises:
        ValueError: If a channel falls outside the range. The usual cause is a wrong channel order.
    """
    scaled = x.reshape(-1, x.shape[-1]) * scale + offset
    ranges = np.stack([scaled.min(axis=0), scaled.max(axis=0)], axis=1)
    names = channel_names() if len(scale) == len(channel_names()) else [str(i) for i in range(len(scale))]
    for k, (low, high) in enumerate(ranges):
        if low < -tolerance or high > 1 + tolerance:
            raise ValueError(f"channel {k} ({names[k]}) rescales to {low:.2f} to {high:.2f}, not 0 to 1")
    return ranges


def summarize(
    analyst: Sequence[list[FrontLine]],
    drawings: Sequence[line_scoring.Drawing],
    drawn_join_km: float,
    match_km: float,
    junction_radius_km: float,
) -> dict[str, float]:
    """Score many analyses with one pair of distances.

    Args:
        analyst: The analyst's fronts of each analysis.
        drawings: The drawn lines of each analysis.
        drawn_join_km: How close drawn line ends must be to each other to count as one place.
        match_km: How close a drawn point and an analyst point must be to count as the same front.
        junction_radius_km: How close arms must come to a junction to count as meeting there.

    Returns:
        The ratios of ``line_scoring.ratios`` plus ``line_f1`` and the lines drawn per analysis.
    """
    totals: collections.Counter[str] = collections.Counter()
    for fronts, drawing in zip(analyst, drawings, strict=True):
        totals.update(line_scoring.score(fronts, drawing, match_km, junction_radius_km, drawn_join_km))
    scores = line_scoring.ratios(dict(totals))
    recall, precision = scores.get("line_recall", 0.0), scores.get("line_precision", 0.0)
    scores["line_f1"] = round(2 * recall * precision / max(recall + precision, 1e-9), 4)
    scores["sections_per_analysis"] = round(sum(len(d.sections) for d in drawings) / max(len(drawings), 1), 2)
    return scores


def load_v202(path: str) -> Any:
    """Load the v2.0.2 network on any Keras 3 backend.

    The file stores a ``fronts>SharedTargetModel``. Training code of that class is not needed to run the network, so
    when ``fronts.model`` (which needs TensorFlow) cannot be imported, a plain model of the same name stands in.
    """
    import keras

    try:
        from fronts.model import SharedTargetModel
    except ImportError:

        @keras.saving.register_keras_serializable(package="fronts")
        class SharedTargetModel(keras.Model):  # type: ignore[no-redef]
            """Stand-in for ``fronts.model.SharedTargetModel``. Runs the network. Does not train it."""

    return keras.models.load_model(path, compile=False, custom_objects={"SharedTargetModel": SharedTargetModel})


def north_first(model: Any) -> Any:
    """Wrap a model that reads latitude north first so it takes south-first data and returns south-first outputs.

    v2.0.2 trained on ERA5 with latitude running from north to south. Our grids run south to north. Without the flip
    the network sees a mirrored atmosphere, and its front probabilities stay soft.

    Args:
        model: A Keras model with inputs and outputs shaped (batch, latitude, longitude, channel).

    Returns:
        A model with the same layers, called with latitude ascending.
    """
    import keras
    from keras import layers

    flip = layers.Lambda(lambda t: t[:, ::-1])
    x_in = keras.Input(model.input_shape[1:])
    outputs = model(flip(x_in))
    return keras.Model(x_in, [flip(o) for o in outputs] if isinstance(outputs, (list, tuple)) else flip(outputs))


def build_model(path: str) -> tuple[Any, Any]:
    """Build the head model on the frozen v2.0.2.

    Args:
        path: The ``.keras`` file of v2.0.2.

    Returns:
        The full model, with outputs (centerline logits, junction logits, arrows, v2.0.2 class probabilities), and a
        view of it with the first three outputs, named ``centre``, ``junction`` and ``arrow``, for training. Both
        share their layers, and only the heads have weights to train.
    """
    import keras
    from keras import layers

    backbone = load_v202(path)
    backbone.trainable = False
    frozen = north_first(
        keras.Model(backbone.input, [backbone.get_layer(FEATURE_LAYER).output, backbone.get_layer(BAND_LAYER).output])
    )
    x_in = keras.Input((None, None, len(channel_names())))
    features, probs = frozen(x_in, training=False)
    shared = layers.Conv2D(64, 3, padding="same", activation="gelu")(layers.Concatenate()([features, probs]))

    def head(out: int, name: str) -> Any:
        y = layers.Conv2D(64, 3, padding="same", activation="gelu")(shared)
        y = layers.Conv2D(64, 3, padding="same", activation="gelu")(y)
        return layers.Conv2D(out, 1, name=name)(y)

    arrows = layers.UnitNormalization(axis=-1, name="arrow")(head(2, "arrow_raw"))
    outputs = [head(1, "centre"), head(3, "junction"), arrows]
    return keras.Model(x_in, [*outputs, probs]), keras.Model(x_in, outputs)


def weighted_bce(pos_weight: float) -> Callable[[Any, Any], Any]:
    """Return a loss: cross entropy on logits, with positive cells weighted up (lines are sparse)."""

    def loss(y_true: Any, y_pred: Any) -> Any:
        from keras import ops

        y_true = ops.cast(y_true, "float32")
        return -ops.mean(pos_weight * y_true * -ops.softplus(-y_pred) + (1.0 - y_true) * -ops.softplus(y_pred))

    return loss


centre_loss = weighted_bce(20.0)
junction_loss = weighted_bce(50.0)


def arrow_loss(y_true: Any, y_pred: Any) -> Any:
    """One minus the cosine between target and predicted arrows, averaged over the cells that have a target arrow."""
    from keras import ops

    target = ops.cast(y_true, "float32") / ARROW_SCALE
    on_line = ops.cast(ops.sum(target**2, axis=-1) > 0.25, "float32")
    angle = 1.0 - ops.sum(target * y_pred, axis=-1)
    return ops.sum(angle * on_line) / ops.maximum(ops.sum(on_line), 1.0)


def rule_drawing(job: tuple) -> line_scoring.Drawing:
    """Run the rule-based spline step of frontfinder-app on one analysis of v2.0.2 bands. Runs in a worker process.

    Args:
        job: (folder of ``splines.py``, bands (type, lat, lon), 850 hPa fields (theta-e, u, v), latitudes,
            longitudes, probability threshold).

    Returns:
        The lines the rule step draws, with the side of each.
    """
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
