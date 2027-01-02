"""The speed check of the pull requests: benchmarks/compare_versions.py."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

import bench  # noqa: E402
import compare_versions  # noqa: E402

FIT = ("linear_8x20_n1e5", "fit")
PREDICT = ("linear_8x20_n1e5", "predict")


def _passes(*fits, memory=20.0):
    """One pass per fit time, in seconds; predict never moves."""
    return [{FIT: (time_s, memory), PREDICT: (0.01, 5.0)} for time_s in fits]


def test_one_slow_turn_is_not_a_slowdown():
    """A neighbour on the same host slows one turn down: the best one counts."""
    before, after = _passes(0.1, 0.1, 0.1), _passes(0.3, 0.101, 0.2)
    assert compare_versions.worse(before, after) == []


def test_a_slowdown_and_a_heavier_fit_are_named():
    assert compare_versions.worse(_passes(0.1), _passes(0.124)) == []
    assert compare_versions.worse(_passes(0.1), _passes(0.14)) == [
        "Fit, Linear 100k: 40% more time"
    ]
    assert compare_versions.worse(_passes(0.1), _passes(0.1, memory=23.0)) == [
        "Fit, Linear 100k: 15% more memory"
    ]


def test_versions_table():
    table = compare_versions.table(_passes(1.0, 1.1), _passes(1.9, 1.0349))
    assert "| Operation | Model | Samples | Before | After | Time | Memory |" in table
    assert (
        "| Fit | Linear | 100k | 1000 ms | 1030 ms | +3% | +0% |" in table
    )  # the best of each side
    assert "| Predict | Linear | 100k | 10 ms | 10 ms | +0% | +0% |" in table
    faster = compare_versions.table(_passes(0.1), _passes(0.05))
    assert "| 100 ms | 50 ms | \u221250% | +0% |" in faster


def test_the_two_versions_take_turns(monkeypatch):
    """Each goes first in its turn: a machine that slows down steadily does so
    for both."""
    order = []

    def one_pass(python, quick):
        order.append(python)
        return _passes(0.1)[0]

    monkeypatch.setattr(compare_versions, "one_pass", one_pass)
    before, after = compare_versions.take_turns("old", "new", 3)
    assert order == ["old", "new", "new", "old", "old", "new"]
    assert len(before) == len(after) == 3


@pytest.mark.parametrize("later, code", [(0.1, 0), (0.14, 1)])
def test_a_slowdown_is_measured_again_before_it_fails(
    monkeypatch, capsys, tmp_path, later, code
):
    times = {"old": [0.1] * 10, "new": [0.14] * 5 + [later] * 5}
    monkeypatch.setattr(
        compare_versions,
        "one_pass",
        lambda python, quick: _passes(times[python].pop(0))[0],
    )
    summary = tmp_path / "summary.md"
    monkeypatch.setenv("GITHUB_STEP_SUMMARY", str(summary))
    assert compare_versions.main(["old", "new"]) == code
    assert times == {"old": [], "new": []}  # five turns, then five more
    assert ("40% more time" in capsys.readouterr().out) is bool(code)
    assert "| Fit | Linear | 100k |" in summary.read_text(encoding="utf-8")


def test_no_second_measure_without_a_slowdown(monkeypatch):
    calls = []
    monkeypatch.delenv("GITHUB_STEP_SUMMARY", raising=False)
    monkeypatch.setattr(
        compare_versions,
        "one_pass",
        lambda python, quick: calls.append(python) or _passes(0.1)[0],
    )
    assert compare_versions.main(["old", "new"]) == 0
    assert len(calls) == 2 * compare_versions.TURNS


def test_a_pass_measures_the_version_of_its_interpreter():
    """It runs this bench.py with another python, so both versions face the
    same workload."""
    measured = compare_versions.one_pass(sys.executable, quick=True)
    assert set(measured) == {(s, op) for s in bench.SCENARIOS for op in bench.OPS}
    assert all(time_s > 0 and memory > 0 for time_s, memory in measured.values())
