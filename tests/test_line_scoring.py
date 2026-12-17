"""Tests for scoring drawn front lines against the analyst's lines."""

import numpy as np
import pytest

from fronts import line_scoring
from fronts.data.csb import FrontLine


def line(front_type: str, points: list[tuple[float, float]]) -> FrontLine:
    lon, lat = zip(*points, strict=True)
    return FrontLine(front_type, np.array(lon), np.array(lat))


def drawing_of(fronts: list[FrontLine], side: str = "left") -> line_scoring.Drawing:
    return line_scoring.Drawing(fronts, [side] * len(fronts), [(f.lon, f.lat) for f in fronts])


OCCLUDED = line("OF", [(-88.7, 45.3), (-84.1, 42.5)])
WARM = line("WF", [(-84.1, 42.3), (-75.0, 39.5)])
COLD = line("CF", [(-84.1, 42.4), (-94.8, 26.4)])
CYCLONE = [OCCLUDED, WARM, COLD]


def test_score_gives_full_marks_to_the_analysts_own_lines() -> None:
    scores = line_scoring.ratios(line_scoring.score(CYCLONE, drawing_of(CYCLONE)))
    for name in ("line_recall", "line_precision", "type_CF", "type_WF", "type_OF", "side_CF", "side_WF", "side_OF"):
        assert scores[name] == 1.0, name
    assert scores["triple_point"] == scores["triple_point_typed"] == scores["drawn_junction"] == 1.0


def test_score_misses_the_triple_point_when_one_arm_is_not_drawn() -> None:
    scores = line_scoring.ratios(line_scoring.score(CYCLONE, drawing_of([WARM, COLD])))
    assert scores["triple_point"] == 0.0
    assert scores["line_precision"] == 1.0
    assert scores["line_recall"] < 1.0


def test_score_needs_the_three_types_for_a_typed_triple_point() -> None:
    mistyped = [line("CF", list(zip(OCCLUDED.lon, OCCLUDED.lat, strict=True))), WARM, COLD]
    scores = line_scoring.ratios(line_scoring.score(CYCLONE, drawing_of(mistyped)))
    assert scores["triple_point"] == 1.0
    assert scores["triple_point_typed"] == 0.0
    assert scores["type_OF"] == 0.0


def test_score_reads_the_symbol_side_from_the_order_and_the_side() -> None:
    backwards = [line("CF", list(zip(COLD.lon[::-1], COLD.lat[::-1], strict=True)))]
    assert line_scoring.ratios(line_scoring.score([COLD], drawing_of(backwards, "left")))["side_CF"] == 0.0
    assert line_scoring.ratios(line_scoring.score([COLD], drawing_of(backwards, "right")))["side_CF"] == 1.0


def test_score_counts_a_drawn_junction_with_no_analyst_junction_near_as_wrong() -> None:
    scores = line_scoring.ratios(line_scoring.score([COLD], drawing_of(CYCLONE)))
    assert scores["drawn_junction"] == 0.0


def test_total_adds_the_counts_of_many_analyses() -> None:
    total = line_scoring.total([{"a_hit": 1.0, "a_all": 2.0}, {"a_hit": 0.5, "a_all": 2.0}])
    assert total == {"a_hit": 1.5, "a_all": 4.0}
    assert line_scoring.ratios(total) == {"a": pytest.approx(0.375)}


def test_score_counts_a_sparse_line_that_passes_through_a_triple_point() -> None:
    # One drawn line runs from the occluded front into the cold front with no point near the triple point.
    through = line("CF", [(-88.7, 45.3), (-94.8, 26.4)])
    analyst = [line("OF", [(-88.7, 45.3), (-91.75, 35.85)]), line("WF", [(-91.75, 35.85), (-82.0, 33.0)])]
    analyst.append(line("CF", [(-91.75, 35.85), (-94.8, 26.4)]))
    drawn = [through, analyst[1]]
    scores = line_scoring.ratios(line_scoring.score(analyst, drawing_of(drawn)))
    assert scores["triple_point"] == 1.0


def test_score_skips_the_side_of_a_drawn_line_that_is_one_point() -> None:
    dot = line("CF", [(-84.1, 42.4), (-84.1, 42.4)])
    counts = line_scoring.score(CYCLONE, drawing_of([dot]))
    assert counts.get("side_CF_all", 0.0) == 0.0
