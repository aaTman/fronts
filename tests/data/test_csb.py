import numpy as np
import pytest

from fronts.data import csb

HIRES = """
093
ASUS02 KWBC 150000
CODSUS

CODED SURFACE FRONTAL POSITIONS
NWS WEATHER PREDICTION CENTER COLLEGE PARK MD
935 PM EDT THU MAR 14 2019

VALID 031500Z
HIGHS 1034 4771165 1031 4051073
LOWS 1000 2351019 989 4540887 989 4870867 1021 3921225 990 6191594 988 6231740
989 6070361
TROF 1860909 1900907
COLD 4240841 4130843 3970848 3770858 3550871 3340886 3120904 2990916 2770934
2700942 2640948
WARM 4230841 4210830 4210819
OCFNT 4530887 4530873 4480856 4370845 4250841
STNRY 6471706 6351730 6231740

$$
"""

LOWRES = """
814
ASUS01 KWBC 150135
CODSUS

CODED SURFACE FRONTAL POSITIONS
NWS WEATHER PREDICTION CENTER COLLEGE PARK MD
935 PM EDT THU MAR 14 2019

VALID 031500Z
HIGHS 1034 48117
LOWS 1000 23102
COLD WK 4987 4788 4689
STNRY WK 26101 27101

$$
"""


def test_parse_token_reads_tenths_of_degrees_west() -> None:
    assert csb.parse_token("4870867") == (-86.7, 48.7)
    assert csb.parse_token("2041000") == (-100.0, 20.4)


def test_parse_token_wraps_longitudes_west_of_the_date_line() -> None:
    lon, lat = csb.parse_token("5201850")
    assert lon == pytest.approx(175.0)
    assert lat == pytest.approx(52.0)


def test_parse_bulletin_reads_valid_time_and_fronts_in_point_order() -> None:
    bulletin = csb.parse_bulletin(HIRES)
    assert bulletin.valid_time == np.datetime64("2019-03-15T00:00")
    assert [f.front_type for f in bulletin.fronts] == ["TROF", "CF", "WF", "OF", "SF"]
    cold = bulletin.fronts[1]
    assert len(cold.lon) == 11  # the record continues on the next line
    assert (cold.lon[0], cold.lat[0]) == (-84.1, 42.4)
    assert (cold.lon[-1], cold.lat[-1]) == (-94.8, 26.4)


def test_parse_bulletin_reads_pressure_centers() -> None:
    bulletin = csb.parse_bulletin(HIRES)
    assert len(bulletin.lows) == 7  # the record continues on the next line
    assert bulletin.lows[1] == (989.0, -88.7, 45.4)
    assert bulletin.highs[0] == (1034.0, -116.5, 47.7)


def test_pressure_center_with_no_pressure_gets_nan() -> None:
    text = HIRES.replace("HIGHS 1034 4771165 1031 4051073", "HIGHS 1034 4771165 4051073 1023 3601071")
    highs = csb.parse_bulletin(text).highs
    assert [h[1:] for h in highs] == [(-116.5, 47.7), (-107.3, 40.5), (-107.1, 36.0)]
    assert highs[0][0] == 1034.0 and np.isnan(highs[1][0]) and highs[2][0] == 1023.0


def test_valid_time_in_december_of_a_bulletin_issued_in_january_uses_the_year_before() -> None:
    text = HIRES.replace("935 PM EDT THU MAR 14 2019", "135 AM EST TUE JAN 01 2019").replace(
        "VALID 031500Z", "VALID 123121Z"
    )
    assert csb.parse_bulletin(text).valid_time == np.datetime64("2018-12-31T21:00")


def test_split_products_keeps_only_high_resolution_bulletins() -> None:
    products = csb.split_products(LOWRES + "\x03\x01" + HIRES)
    assert len(products) == 1
    assert "ASUS02" in products[0]


def test_parse_bulletin_rejects_the_low_resolution_format() -> None:
    with pytest.raises(ValueError, match="7 digits"):
        csb.parse_bulletin(LOWRES)
