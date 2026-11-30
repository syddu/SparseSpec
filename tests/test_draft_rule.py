"""Tests of serve/scheduler/draft_rule.py (no engine needed)."""
import importlib.util
from pathlib import Path

import pytest

_spec = importlib.util.spec_from_file_location(
    "draft_rule", Path(__file__).resolve().parents[1] / "serve/scheduler/draft_rule.py"
)
dr = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(dr)


def test_empty_rule_keeps_the_stride():
    assert dr.parse("", 6) is None and dr.draft_length(None, 3, 6) == 6


def test_smallest_applicable_threshold_wins():
    rule = dr.parse("12:4, 4:2", 6)
    assert rule == [(4, 2), (12, 4)]
    assert [dr.draft_length(rule, n, 6) for n in (1, 4, 5, 12, 13, 128)] == [2, 2, 4, 4, 6, 6]


def test_invalid_entries():
    for bad in ("12:1", "12:7", "0:4", "x:4"):
        with pytest.raises(ValueError):
            dr.parse(bad, 6)
