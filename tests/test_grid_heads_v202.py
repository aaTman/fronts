import numpy as np
import pytest

from fronts import grid_heads_v202 as gh
from fronts.data.csb import FrontLine


def test_channel_names_put_levels_outer_and_variables_inner_then_the_single_level_fields() -> None:
    names = gh.channel_names()
    assert len(names) == 27
    assert names[:5] == [
        "equivalent_potential_temperature_1000",
        "u_component_of_wind_1000",
        "v_component_of_wind_1000",
        "specific_humidity_1000",
        "equivalent_potential_temperature_925",
    ]
    assert names[-3:] == ["10m_u_component_of_wind", "10m_v_component_of_wind", "geopotential_at_surface"]


def test_channel_index_finds_the_850_hpa_fields() -> None:
    assert gh.channel_index("equivalent_potential_temperature", 850) == 8
    assert gh.channel_index("v_component_of_wind", 850) == 10


def test_normalization_check_accepts_inputs_the_model_rescales_into_zero_to_one() -> None:
    scale, offset = np.array([0.01, 0.5]), np.array([-1.0, 0.0])
    x = np.array([[[[150.0, 0.5], [190.0, 1.5]]]])
    np.testing.assert_allclose(gh.check_normalization(x, scale, offset), [[0.5, 0.9], [0.25, 0.75]])


def test_normalization_check_rejects_inputs_in_the_wrong_channel_order() -> None:
    scale, offset = np.array([0.01, 0.5]), np.array([-1.0, 0.0])
    x = np.array([[[[0.5, 150.0], [1.5, 190.0]]]])
    with pytest.raises(ValueError, match="channel 0"):
        gh.check_normalization(x, scale, offset)


def test_summarize_gives_line_f1_of_a_perfect_drawing() -> None:
    from fronts import line_scoring

    analyst = [FrontLine("CF", np.array([-100.0, -95.0]), np.array([40.0, 40.0]))]
    drawing = line_scoring.Drawing(analyst, ["left"], [(analyst[0].lon, analyst[0].lat)])
    scores = gh.summarize([analyst], [drawing], drawn_join_km=25.0, match_km=50.0, junction_radius_km=75.0)
    assert scores["line_f1"] == 1.0


def test_arrow_loss_is_zero_for_matching_arrows_and_two_for_opposite_ones_and_ignores_empty_cells() -> None:
    pytest.importorskip("keras")
    target = np.zeros((1, 2, 2, 2), dtype=np.int8)
    target[0, 0, 0] = (gh.ARROW_SCALE, 0)
    pred = np.zeros((1, 2, 2, 2), dtype=np.float32)
    pred[0, 0, 0] = (1.0, 0.0)
    pred[0, 1, 1] = (0.0, 1.0)
    assert float(gh.arrow_loss(target, pred)) == pytest.approx(0.0, abs=1e-6)
    pred[0, 0, 0] = (-1.0, 0.0)
    assert float(gh.arrow_loss(target, pred)) == pytest.approx(2.0, abs=1e-6)


def test_centerline_loss_weights_missed_line_cells_more_than_false_alarms() -> None:
    pytest.importorskip("keras")
    line = np.ones((1, 2, 2, 1), dtype=np.uint8)
    none = np.zeros((1, 2, 2, 1), dtype=np.uint8)
    missed = float(gh.centre_loss(line, np.full((1, 2, 2, 1), -3.0, dtype=np.float32)))
    false_alarm = float(gh.centre_loss(none, np.full((1, 2, 2, 1), 3.0, dtype=np.float32)))
    assert missed > 10 * false_alarm


def test_north_first_runs_a_model_that_reads_latitude_north_first_on_south_first_data() -> None:
    import keras
    from keras import layers

    inputs = keras.Input((4, 3, 2))
    north_first_model = keras.Model(inputs, layers.Lambda(lambda t: keras.ops.cumsum(t, axis=1))(inputs))
    x = np.random.default_rng(0).random((1, 4, 3, 2)).astype("float32")
    wrapped = gh.north_first(north_first_model)
    expected = np.cumsum(x[:, ::-1], axis=1)[:, ::-1]
    np.testing.assert_allclose(np.asarray(wrapped(x)), expected, rtol=1e-5)
