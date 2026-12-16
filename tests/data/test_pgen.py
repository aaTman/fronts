"""Tests for the PGEN XML front reader."""

import pathlib

import numpy as np
import pytest

from fronts.data import pgen

XML = """<?xml version="1.0" encoding="UTF-8" standalone="yes"?>
<Products><Product><Layer><DrawableElement>
<Line pgenType="LINE_SOLID" pgenCategory="Lines" flipSide="false">
<Point Lat=" 46.4" Lon="-177.2"/><Point Lat=" 46.6" Lon="-178.0"/>
</Line>
<Line pgenCategory="Front" pgenType="COLD_FRONT">
<Point Lat=" 40.0" Lon="-90.0"/><Point Lat=" 35.0" Lon="-95.5"/><Point Lat=" 30.0" Lon="-99.0"/>
</Line>
<Line pgenCategory="Front" pgenType="WARM_FRONT_DISS" flipSide="true">
<Point Lat=" 40.0" Lon="-90.0"/><Point Lat=" 39.0" Lon="-85.0"/>
</Line>
<Line pgenCategory="Front" pgenType="SQUALL_LINE">
<Point Lat=" 30.0" Lon="-90.0"/><Point Lat=" 29.0" Lon="-85.0"/>
</Line>
</DrawableElement></Layer></Product></Products>
"""


def test_read_fronts_keeps_point_order_stage_and_flip_flag(tmp_path: pathlib.Path) -> None:
    path = tmp_path / "pres_pmsl_2019010112f000.xml"
    path.write_text(XML)
    cold, warm = pgen.read_fronts(path)
    assert cold.front.front_type == "CF"
    assert np.array_equal(cold.front.lon, [-90.0, -95.5, -99.0])
    assert np.array_equal(cold.front.lat, [40.0, 35.0, 30.0])
    assert (cold.stage, cold.flip_side) == ("", None)
    assert (warm.front.front_type, warm.stage, warm.flip_side) == ("WF", "DISS", True)


@pytest.mark.parametrize(
    ("name", "expected"),
    [
        ("pres_pmsl_2019010112f000.xml", "2019-01-01T12"),
        ("20250101_2145_18_MPC_final-anal_OPC_SFC_ANAL.xml", "2025-01-01T18"),
    ],
)
def test_valid_time_reads_both_file_name_patterns(name: str, expected: str) -> None:
    assert pgen.valid_time(name) == np.datetime64(expected)


def test_valid_time_rejects_other_names() -> None:
    with pytest.raises(ValueError, match="No valid time"):
        pgen.valid_time("notes.xml")
