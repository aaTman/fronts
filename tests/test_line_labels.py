import numpy as np
import pytest

from fronts import line_labels
from fronts.data.csb import FrontLine

GRID_LAT = np.arange(0.0, 90.1, 1.5)
GRID_LON = np.arange(150.0, 360.0, 1.5)


def line(front_type: str, points: list[tuple[float, float]]) -> FrontLine:
    lon, lat = zip(*points, strict=True)
    return FrontLine(front_type, np.array(lon), np.array(lat))


def test_resample_spaces_points_evenly_and_keeps_both_ends() -> None:
    lon, lat = line_labels.resample(np.array([-100.0, -100.0]), np.array([40.0, 44.5]), spacing_km=50.0)
    steps = line_labels.haversine_km(lon[:-1], lat[:-1], lon[1:], lat[1:])
    assert (lat[0], lat[-1]) == (40.0, 44.5)
    assert len(lon) == 11
    np.testing.assert_allclose(steps, steps[0], rtol=1e-6)


def test_resample_carries_on_across_the_date_line() -> None:
    lon, _ = line_labels.resample(np.array([179.0, -179.0]), np.array([50.0, 50.0]), spacing_km=20.0)
    assert lon.min() == 179.0 and lon.max() == pytest.approx(181.0)


def test_left_normals_of_a_line_going_north_point_west() -> None:
    east, north = line_labels.left_normals(np.array([-100.0, -100.0, -100.0]), np.array([40.0, 41.0, 42.0]))
    np.testing.assert_allclose(east, -1.0)
    np.testing.assert_allclose(north, 0.0, atol=1e-12)


def test_sample_grid_interpolates_and_accepts_negative_longitudes() -> None:
    grid = np.broadcast_to(GRID_LON, (len(GRID_LAT), len(GRID_LON)))
    values = line_labels.sample_grid(grid, GRID_LAT, GRID_LON, np.array([-100.0, -99.25]), np.array([40.0, 40.7]))
    np.testing.assert_allclose(values, [260.0, 260.75])


def test_sample_grid_gives_nan_off_the_grid() -> None:
    grid = np.ones((len(GRID_LAT), len(GRID_LON)))
    values = line_labels.sample_grid(grid, GRID_LAT, GRID_LON, np.array([10.0, -100.0]), np.array([40.0, -5.0]))
    assert np.isnan(values).all()


def test_left_minus_right_is_positive_when_the_left_side_is_warmer() -> None:
    # Temperature rises to the east. A line going south has the east on its left.
    grid = np.broadcast_to(GRID_LON, (len(GRID_LAT), len(GRID_LON))).astype(float)
    south = line("CF", [(-100.0, 45.0), (-100.0, 40.0)])
    north = line("CF", [(-100.0, 40.0), (-100.0, 45.0)])
    assert line_labels.left_minus_right(grid, GRID_LAT, GRID_LON, south, offset_km=200.0) > 3.0
    assert line_labels.left_minus_right(grid, GRID_LAT, GRID_LON, north, offset_km=200.0) < -3.0


def test_leftward_motion_is_positive_when_the_later_front_lies_to_the_left() -> None:
    now = line("CF", [(-100.0, 45.0), (-100.0, 40.0)])  # going south, so east is left
    later = line("CF", [(-99.0, 45.0), (-99.0, 40.0)])
    moved = line_labels.leftward_motion_km(now, [later], max_km=300.0)
    assert moved == pytest.approx(81.0, abs=4.0)
    assert line_labels.leftward_motion_km(later, [now], max_km=300.0) == pytest.approx(-81.0, abs=4.0)


def test_leftward_motion_is_nan_with_no_front_in_reach() -> None:
    now = line("CF", [(-100.0, 45.0), (-100.0, 40.0)])
    far = line("CF", [(-80.0, 45.0), (-80.0, 40.0)])
    assert np.isnan(line_labels.leftward_motion_km(now, [far], max_km=300.0))
    assert np.isnan(line_labels.leftward_motion_km(now, [], max_km=300.0))


def test_find_junctions_joins_three_fronts_that_share_an_end() -> None:
    fronts = [
        line("OF", [(-88.7, 45.3), (-84.1, 42.5)]),
        line("WF", [(-84.1, 42.3), (-75.0, 39.5)]),
        line("CF", [(-84.1, 42.4), (-94.8, 26.4)]),
    ]
    junctions = line_labels.find_junctions(fronts, radius_km=50.0)
    triple = [j for j in junctions if len(j.ends) == 3]
    assert len(triple) == 1
    assert triple[0].ends == [(0, -1), (1, 0), (2, 0)]
    assert line_labels.junction_kind(triple[0], fronts) == "CF+OF+WF"
    assert sorted(len(j.ends) for j in junctions) == [1, 1, 1, 3]


def test_find_junctions_records_a_front_that_ends_on_the_middle_of_another() -> None:
    fronts = [
        line("CF", [(-100.0, 45.0), (-100.0, 40.0), (-100.0, 35.0)]),
        line("TROF", [(-100.1, 40.0), (-105.0, 40.0)]),
    ]
    junctions = line_labels.find_junctions(fronts, radius_km=50.0)
    tee = next(j for j in junctions if j.through)
    assert tee.ends == [(1, 0)]
    assert tee.through == [0]
    assert line_labels.junction_kind(tee, fronts) == "TROF on CF"


def test_rasterize_bands_draws_each_type_on_its_own_layer_and_widens_it() -> None:
    lat = np.arange(30.0, 50.25, 0.25)
    lon = np.arange(250.0, 270.25, 0.25)
    fronts = [line("CF", [(-100.0, 45.0), (-100.0, 40.0)]), line("WF", [(-100.0, 40.0), (-95.0, 40.0)])]
    thin = line_labels.rasterize_bands(fronts, ["CF", "WF"], lat, lon, dilation=0)
    wide = line_labels.rasterize_bands(fronts, ["CF", "WF"], lat, lon, dilation=1)
    assert thin.shape == (2, len(lat), len(lon))
    assert thin[0].sum() == 21 and thin[1].sum() == 21  # 5 degrees at 0.25 spacing, both ends included
    assert thin[0][:, lon == 260.0].sum() == 21 and thin[1][lat == 40.0, :].sum() == 21
    assert wide[0].sum() == 3 * 23


def test_rasterize_bands_leaves_out_points_off_the_grid() -> None:
    lat = np.arange(30.0, 50.25, 0.25)
    lon = np.arange(250.0, 270.25, 0.25)
    bands = line_labels.rasterize_bands([line("CF", [(-100.0, 49.0), (-100.0, 55.0)])], ["CF"], lat, lon, dilation=0)
    assert bands[0].sum() == 5  # 49.0 to 50.0


def test_coverage_is_the_share_of_points_near_the_reference_points() -> None:
    lon = np.array([-100.0, -100.0, -100.0, -100.0])
    lat = np.array([40.0, 41.0, 42.0, 43.0])
    share = line_labels.coverage(lon, lat, np.array([-100.1, -100.1]), np.array([40.0, 41.0]), max_km=50.0)
    assert share == 0.5


def test_symbol_side_agrees_for_opposite_directions_with_opposite_sides() -> None:
    south = line("CF", [(-100.0, 45.0), (-100.0, 40.0)])  # symbols on the left point east
    lon, lat = line_labels.resample(np.array([-100.2, -100.2]), np.array([40.0, 45.0]), 50.0)  # going north
    assert line_labels.side_agreement(lon, lat, "right", [south]) == 1.0
    assert line_labels.side_agreement(lon, lat, "left", [south]) == 0.0


def test_side_agreement_is_nan_with_no_analyst_front() -> None:
    lon, lat = line_labels.resample(np.array([-100.2, -100.2]), np.array([40.0, 45.0]), 50.0)
    assert np.isnan(line_labels.side_agreement(lon, lat, "left", []))


def test_arms_at_counts_one_for_an_end_and_two_for_a_line_going_through() -> None:
    through = (np.array([-100.0, -100.0, -100.0]), np.array([45.0, 40.0, 35.0]))
    ending = (np.array([-100.1, -105.0]), np.array([40.0, 40.0]))
    far = (np.array([-80.0, -80.0]), np.array([45.0, 40.0]))
    assert line_labels.arms_at(-100.0, 40.0, [through, ending, far], radius_km=50.0) == 3
    assert line_labels.arms_at(-100.0, 45.0, [through, ending, far], radius_km=50.0) == 1


def test_join_ends_moves_ends_that_nearly_meet_to_one_shared_point() -> None:
    cold = FrontLine("CF", np.array([-90.0, -92.0]), np.array([40.2, 35.0]))
    warm = FrontLine("WF", np.array([-89.8, -85.0]), np.array([40.0, 39.0]))
    far = FrontLine("SF", np.array([-70.0, -65.0]), np.array([30.0, 30.0]))
    joined = line_labels.join_ends([cold, warm, far], radius_km=100.0)
    assert (joined[0].lon[0], joined[0].lat[0]) == pytest.approx((-89.9, 40.1))
    assert (joined[1].lon[0], joined[1].lat[0]) == pytest.approx((-89.9, 40.1))
    assert (joined[0].lon[-1], joined[0].lat[-1]) == (-92.0, 35.0)
    assert np.array_equal(joined[2].lon, far.lon)
    assert cold.lon[0] == -90.0
