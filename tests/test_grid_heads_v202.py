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
