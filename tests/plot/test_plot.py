import numpy as np
import pytest
import xarray as xr

from fronts.plot import plot
from fronts.plot.plot import _normalize_wrapping_longitudes


def _make_da(lats: np.ndarray, lons: np.ndarray) -> xr.DataArray:
    rng = np.random.default_rng(0)
    return xr.DataArray(
        rng.random((len(lats), len(lons))).astype(np.float32),
        dims=["latitude", "longitude"],
        coords={"latitude": lats, "longitude": lons},
    )


@pytest.mark.parametrize(
    "lon_min,input_lons,expected_lons",
    [
        (
            130.0,
            np.concatenate([np.arange(130.0, 360.0, 0.25), np.arange(0.0, 10.0, 0.25)]),
            np.concatenate([np.arange(130.0, 360.0, 0.25), np.arange(360.0, 370.0, 0.25)]),
        ),
        (
            0.0,
            np.arange(0.0, 360.0, 0.25),
            np.arange(0.0, 360.0, 0.25),
        ),
    ],
)
def test_normalize_wrapping_longitudes(
    lon_min: float,
    input_lons: np.ndarray,
    expected_lons: np.ndarray,
) -> None:
    lats = np.arange(0.25, 81.0, 0.25)
    da = _make_da(lats, input_lons)
    result = _normalize_wrapping_longitudes(da, lon_min)
    np.testing.assert_array_almost_equal(result.longitude.values, expected_lons)


def test_normalize_wrapping_longitudes_monotonic_after_sortby() -> None:
    lats = np.arange(80.0, 0.0, -0.25)
    lons = np.concatenate([np.arange(130.0, 360.0, 0.25), np.arange(0.0, 10.0, 0.25)])
    da = _make_da(lats, lons)

    result = _normalize_wrapping_longitudes(da, lon_min=130.0).sortby("latitude").sortby("longitude")

    assert np.all(np.diff(result.latitude.values) > 0), "latitude not monotonically increasing"
    assert np.all(np.diff(result.longitude.values) > 0), "longitude not monotonically increasing"


def test_reliability_from_counts_matches_hand_computed_bins() -> None:
    # Counts at thresholds 0.1, 0.5, 0.9: bin [0.1, 0.5) holds 4 hits and 24 misses, bin [0.5, 0.9) holds 6 and 6.
    tp = np.array([10.0, 6.0, 0.0])
    fp = np.array([30.0, 6.0, 0.0])
    np.testing.assert_allclose(plot.reliability_from_counts(tp, fp), [4 / 28, 0.5])


def test_reliability_from_counts_leaves_empty_bins_blank() -> None:
    """A bin with no forecasts is NaN, not 0, so the line stops where the model never forecasts."""
    tp = np.array([5.0, 5.0, 0.0])
    fp = np.array([5.0, 5.0, 0.0])
    result = plot.reliability_from_counts(tp, fp)
    assert np.isnan(result[0])
    assert result[1] == pytest.approx(0.5)


def test_lite_diagram_has_a_reliability_panel() -> None:
    thresholds = np.array([0.1, 0.5, 0.9], dtype=np.float32)
    fig = plot.plot_performance_diagram_lite(
        front_type="CF",
        thresholds=thresholds,
        tp=np.array([10.0, 6.0, 1.0]),
        fp=np.array([30.0, 6.0, 1.0]),
        tn=np.array([60.0, 84.0, 89.0]),
        fn=np.array([0.0, 4.0, 9.0]),
    )
    titles = [ax.get_title() for ax in fig.axes]
    plot.plt.close(fig)
    assert any("Reliability" in t for t in titles)
