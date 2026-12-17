import numpy as np

from fronts import grid_trace, line_labels, line_scoring

GRID_LAT = np.arange(30.0, 60.1, 0.75)
GRID_LON = np.arange(240.0, 300.1, 0.75)
SHAPE = (len(GRID_LAT), len(GRID_LON))


def blank() -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    return np.zeros(SHAPE), np.zeros((3, *SHAPE)), np.zeros((2, *SHAPE)), np.zeros((4, *SHAPE))


def draw(centre: np.ndarray, bands: np.ndarray, kind: int, cells: list[tuple[int, int]]) -> None:
    for row, col in cells:
        centre[row, col] = 1.0
        bands[kind, row, col] = 1.0


def trace(centre: np.ndarray, junctions: np.ndarray, arrows: np.ndarray, bands: np.ndarray) -> line_scoring.Drawing:
    return grid_trace.trace(centre, junctions, arrows, bands, GRID_LAT, GRID_LON, min_cells=3)


def test_a_straight_line_gives_one_section_with_the_top_type() -> None:
    centre, junctions, arrows, bands = blank()
    draw(centre, bands, 3, [(20, c) for c in range(20, 50)])
    drawing = trace(centre, junctions, arrows, bands)
    assert [s.front_type for s in drawing.sections] == ["OF"]
    section = drawing.sections[0]
    assert abs(section.lon.min() - GRID_LON[20]) < 1.0 and abs(section.lon.max() - GRID_LON[49]) < 1.0
    np.testing.assert_allclose(section.lat, GRID_LAT[20], atol=0.1)


def test_specks_shorter_than_min_cells_are_dropped() -> None:
    centre, junctions, arrows, bands = blank()
    draw(centre, bands, 0, [(20, 20), (20, 21)])
    assert trace(centre, junctions, arrows, bands).sections == []


def test_arrows_set_the_point_order_so_symbols_are_on_the_left() -> None:
    centre, junctions, arrows, bands = blank()
    draw(centre, bands, 0, [(20, c) for c in range(20, 50)])
    arrows[1, 20, 20:50] = 1.0
    drawing = trace(centre, junctions, arrows, bands)
    assert drawing.sides == ["left"]
    assert drawing.sections[0].lon[0] < drawing.sections[0].lon[-1]
    arrows[1, 20, 20:50] = -1.0
    drawing = trace(centre, junctions, arrows, bands)
    assert drawing.sections[0].lon[0] > drawing.sections[0].lon[-1]


def test_a_junction_joins_three_arms_at_one_point_with_their_own_types() -> None:
    centre, junctions, arrows, bands = blank()
    hub = (20, 40)
    draw(centre, bands, 0, [(20 + k, 40 - k) for k in range(1, 15)])
    draw(centre, bands, 1, [(20 + k, 40 + k) for k in range(1, 15)])
    draw(centre, bands, 3, [(20 - k, 40) for k in range(1, 15)])
    centre[hub] = 1.0
    junctions[0, hub[0] - 1 : hub[0] + 2, hub[1] - 1 : hub[1] + 2] = 1.0
    drawing = trace(centre, junctions, arrows, bands)
    assert sorted(s.front_type for s in drawing.sections) == ["CF", "OF", "WF"]
    hub_lon, hub_lat = GRID_LON[hub[1]], GRID_LAT[hub[0]]
    arms = line_labels.arms_at(hub_lon, hub_lat, [line_labels.resample(*ln, 25.0) for ln in drawing.lines], 40.0)
    assert arms == 3


def test_without_a_junction_map_a_branch_stays_one_line() -> None:
    centre, junctions, arrows, bands = blank()
    draw(centre, bands, 0, [(20, c) for c in range(20, 50)])
    draw(centre, bands, 0, [(20 + k, 35) for k in range(1, 10)])
    assert len(trace(centre, junctions, arrows, bands).sections) == 1


def test_a_single_cell_is_dropped_even_when_min_cells_is_one() -> None:
    centre, junctions, arrows, bands = blank()
    draw(centre, bands, 0, [(20, 20)])
    assert grid_trace.trace(centre, junctions, arrows, bands, GRID_LAT, GRID_LON, min_cells=1).sections == []
