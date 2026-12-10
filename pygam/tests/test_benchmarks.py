"""Benchmark harness contract tests (M3-00, #99, #471).

The harness is dev tooling under benchmarks/; these tests pin its
structure so later M3 tasks can rely on its output shape.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

import bench  # noqa: E402


def test_quick_run_returns_required_structure():
    results = bench.run(quick=True)
    assert set(results) == set(bench.SCENARIOS)
    for scenario in results.values():
        assert set(scenario) == set(bench.OPS)
        for measurement in scenario.values():
            assert isinstance(measurement["time_s"], float)
            assert measurement["time_s"] > 0
            assert isinstance(measurement["peak_mem_mb"], float)
            assert measurement["peak_mem_mb"] > 0


def test_quick_run_is_small():
    """Quick mode must stay fast enough for the test suite."""
    import time

    start = time.perf_counter()
    bench.run(quick=True)
    assert time.perf_counter() - start < 20


@pytest.mark.parametrize("op", ["fit", "gridsearch", "confidence_intervals"])
def test_every_operation_measured(op):
    results = bench.run(quick=True)
    for scenario in results.values():
        assert op in scenario
