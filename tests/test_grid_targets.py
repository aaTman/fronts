import numpy as np

from fronts import grid_targets
from fronts.data.csb import FrontLine

GRID_LAT = np.arange(30.0, 60.1, 0.75)
GRID_LON = np.arange(240.0, 280.1, 0.75)


def line(front_type: str, points: list[tuple[float, float]]) -> FrontLine:
    lon, lat = zip(*points, strict=True)
    return FrontLine(front_type, np.array(lon), np.array(lat))


def test_centerline_is_one_cell_wide_along_a_line() -> None:
    fronts = [line("CF", [(-110.0, 40.0), (-100.0, 40.0)])]
    centre = grid_targets.centerline(fronts, GRID_LAT, GRID_LON)
    row = int(np.rint((40.0 - GRID_LAT[0]) / 0.75))
    assert centre.dtype == np.float32
    assert centre[row].sum() >= 12
    assert centre.sum() == centre[row].sum()


def test_centerline_leaves_out_troughs() -> None:
    centre = grid_targets.centerline([line("TROF", [(-110.0, 40.0), (-100.0, 40.0)])], GRID_LAT, GRID_LON)
    assert centre.sum() == 0


def test_junction_map_marks_a_triple_point_and_free_ends() -> None:
    fronts = [
        line("CF", [(-110.0, 45.0), (-105.0, 40.0)]),
        line("WF", [(-100.0, 45.0), (-105.0, 40.0)]),
        line("OF", [(-105.0, 40.0), (-105.0, 35.0)]),
    ]
    junctions = grid_targets.junction_map(fronts, GRID_LAT, GRID_LON, radius_km=50.0, dilation=0)
    assert junctions.shape == (3, len(GRID_LAT), len(GRID_LON))
    row, col = np.unravel_index(junctions[grid_targets.TRIPLE].argmax(), junctions.shape[1:])
    assert abs(GRID_LAT[row] - 40.0) <= 0.375 and abs(GRID_LON[col] - 255.0) <= 0.375
    assert junctions[grid_targets.TRIPLE].sum() == 1
    assert junctions[grid_targets.FREE_END].sum() == 3
    assert junctions[grid_targets.OTHER_JOIN].sum() == 0


def test_junction_map_marks_two_fronts_that_meet_as_another_join() -> None:
    fronts = [line("CF", [(-110.0, 40.0), (-105.0, 40.0)]), line("SF", [(-105.0, 40.0), (-100.0, 40.0)])]
    junctions = grid_targets.junction_map(fronts, GRID_LAT, GRID_LON, radius_km=50.0, dilation=0)
    assert junctions[grid_targets.OTHER_JOIN].sum() == 1
    assert junctions[grid_targets.TRIPLE].sum() == 0


def test_side_arrows_point_left_of_the_line_order_on_the_centerline_only() -> None:
    fronts = [line("CF", [(-110.0, 40.0), (-100.0, 40.0)])]
    arrows = grid_targets.side_arrows(fronts, GRID_LAT, GRID_LON)
    centre = grid_targets.centerline(fronts, GRID_LAT, GRID_LON) > 0
    assert arrows.shape == (2, len(GRID_LAT), len(GRID_LON))
    np.testing.assert_allclose(arrows[0][centre], 0.0, atol=1e-6)
    np.testing.assert_allclose(arrows[1][centre], 1.0, atol=1e-6)
    assert np.abs(arrows[:, ~centre]).sum() == 0


def test_side_arrows_turn_over_when_the_point_order_is_reversed() -> None:
    forward = [line("CF", [(-110.0, 40.0), (-100.0, 40.0)])]
    backward = [line("CF", [(-100.0, 40.0), (-110.0, 40.0)])]
    north = grid_targets.side_arrows(forward, GRID_LAT, GRID_LON)
    south = grid_targets.side_arrows(backward, GRID_LAT, GRID_LON)
    np.testing.assert_allclose(north, -south, atol=1e-6)
