"""Benchmark harness contract tests (M3-00, #99, #471).

The harness is dev tooling under benchmarks/; these tests pin its
structure so later M3 tasks can rely on its output shape.
"""

import csv
import json
import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

import bench  # noqa: E402
import compare_pygam  # noqa: E402
import differential  # noqa: E402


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


def _npz(path, reml):
    np.savez(
        path,
        **{
            "1/family": np.array("linear"),
            "1/terms": np.array("s(0)"),
            "1/REML": np.asarray(reml, dtype=float),
        },
    )


def test_compare_does_not_bless_outputs_because_the_reference_has_nans(tmp_path):
    """A drift in the jointly-finite entries must fail even when the
    reference also carries NaNs there (the REML None sentinel makes
    reference NaNs common): 'the reference had NaN' fixes the filled
    positions, never the rest of the output."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.nan, 1.0])
    _npz(new, [5.0, 2.0])  # position 0 filled, position 1 drifted past 1e-6
    assert differential.compare(str(ref), str(new)) is True


def test_compare_fails_when_the_new_code_fills_a_nan(tmp_path, capsys):
    """NaN -> finite is a change like another: a wanted one goes with a new
    reference, an unwanted one must not end in exit code 0."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.nan, 1.0])
    _npz(new, [5.0, 1.0])
    assert differential.compare(str(ref), str(new)) is True
    assert "1 NaN->finite" in capsys.readouterr().out


def test_compare_fails_when_an_infinity_is_cleared(tmp_path, capsys):
    """inf -> finite is what a REML without its singularity check looks like:
    it was listed as fixed, with exit code 0."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.inf, 1.0])
    _npz(new, [5.0, 1.0])
    assert differential.compare(str(ref), str(new)) is True
    assert "1 inf->finite" in capsys.readouterr().out


def test_compare_accepts_the_same_non_finite_values(tmp_path):
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.nan, np.inf, 1.0])
    _npz(new, [np.nan, np.inf, 1.0])
    assert differential.compare(str(ref), str(new)) is False


def test_compare_counts_the_fits_that_raise_on_both_sides(tmp_path, capsys):
    """The same error on both sides is no difference, but nothing was compared:
    11 of the 300 models raised IndexError without anyone seeing it."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    for path in (ref, new):
        np.savez(path, **{"1/search:error": np.array("IndexError")})
    assert differential.compare(str(ref), str(new)) is False
    assert "1 fit(s) raise on both sides: IndexError 1" in capsys.readouterr().out


def test_compare_reports_an_unknown_output_without_raising(tmp_path, capsys):
    """An output with no tolerance entry is reported as a failure with
    its name - never a TypeError from judging against a None
    tolerance."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    np.savez(ref, **{"1/mystery": np.asarray([1.0])})
    np.savez(new, **{"1/mystery": np.asarray([2.0])})
    assert differential.compare(str(ref), str(new)) is True
    assert "1/mystery" in capsys.readouterr().out


def test_bench_exposes_the_shared_measurement_constants():
    """The pyGAM mirror reads these: one source for the methodology
    numbers, so the two harnesses cannot drift apart."""
    import bench

    assert bench.QUICK_N == 600
    assert bench.LAM_GRID.shape == (7,)
    assert bench.LAM_GRID_QUICK.shape == (2,)


def test_bench_pygam_mirrors_the_origam_scenarios():
    """The pyGAM mirror derives its scenario table from bench.py: same
    names, same sizes, one kind per model class - the two harnesses
    cannot drift apart, and pygam is not needed to pin that."""
    import bench
    import bench_pygam

    assert bench_pygam.OPS is bench.OPS
    assert list(bench_pygam.SCENARIOS) == list(bench.SCENARIOS)
    for name, cfg in bench.SCENARIOS.items():
        mine = bench_pygam.SCENARIOS[name]
        assert mine["n"] == cfg["n"]
        model = cfg.get("model")
        kind = (
            "poisson"
            if model is bench.PoissonGAM
            else "logistic"
            if model is bench.LogisticGAM
            else "linear"
        )
        assert mine["kind"] == kind
        assert "model" not in mine


def test_compare_fails_on_inf_to_nan_and_sign_flips(tmp_path, capsys):
    """The remaining non-finite state changes: inf -> NaN and an inf sign
    flip."""
    ref, new = tmp_path / "ref.npz", tmp_path / "new.npz"
    _npz(ref, [np.inf, -np.inf])
    _npz(new, [np.nan, np.inf])
    assert differential.compare(str(ref), str(new)) is True
    out = capsys.readouterr().out
    assert "1 inf->NaN" in out
    assert "1 inf->inf sign flip" in out


def _measured(time_s, peak_mem_mb):
    return {"time_s": time_s, "peak_mem_mb": peak_mem_mb}


def _machine(speedup=8.0, commit="4363526", processor="AMD EPYC 7763"):
    """The file that "measure" writes on one machine: the C kernels fit in
    0.25 s, the NumPy ones in 0.5 s, and pyGAM takes speedup times longer
    than the C kernels."""
    ops = {
        "pygam": {"fit": _measured(speedup / 4, 100.0), "predict": _measured(0.5, 9.0)},
        "numpy": {"fit": _measured(0.5, 50.0), "predict": _measured(0.25, 3.0)},
        "c": {"fit": _measured(0.25, 20.0), "predict": _measured(0.125, 3.0)},
    }
    return {
        "date": "2027-01-02",
        "commit": commit,
        "processor": processor,
        "pygam_version": "0.12.0",
        "sides": {side: {"linear_8x20_n1e4": ops[side]} for side in ops},
    }


def test_benchmark_csv(tmp_path):
    """The file holds one run: a row per machine, scenario and operation. The
    former runs are in the history of git, so nothing is read back."""
    out = tmp_path / "benchmarks.csv"
    out.write_text("date,commit,scenario\n2026-12-28,1de1b65,an older run\n")
    compare_pygam.write_csv(out, [_machine(), _machine(processor="Intel Xeon 8370C")])
    assert out.read_text() == (
        "date,commit,machine,processor,scenario,op,pygam_time_s,numpy_time_s,"
        "c_time_s,pygam_mem_mb,numpy_mem_mb,c_mem_mb\n"
        "2027-01-02,4363526,1,AMD EPYC 7763,linear_8x20_n1e4,fit,"
        "2.0,0.5,0.25,100.0,50.0,20.0\n"
        "2027-01-02,4363526,1,AMD EPYC 7763,linear_8x20_n1e4,predict,"
        "0.5,0.25,0.125,9.0,3.0,3.0\n"
        "2027-01-02,4363526,2,Intel Xeon 8370C,linear_8x20_n1e4,fit,"
        "2.0,0.5,0.25,100.0,50.0,20.0\n"
        "2027-01-02,4363526,2,Intel Xeon 8370C,linear_8x20_n1e4,predict,"
        "0.5,0.25,0.125,9.0,3.0,3.0\n"
    )


def test_benchmark_rejects_mismatched_sides():
    """A scenario measured on one side only would silently bias every
    ratio - refused."""
    machine = _machine()
    machine["sides"]["c"] = {"poisson_8x20_n1e5": {"fit": _measured(1.0, 1.0)}}
    with pytest.raises(ValueError, match="scenario"):
        compare_pygam.check([machine])
    machine = _machine()
    del machine["sides"]["numpy"]["linear_8x20_n1e4"]["predict"]
    with pytest.raises(ValueError, match="scenario"):
        compare_pygam.check([machine])


def test_benchmark_rejects_two_versions():
    """The median of two commits is the speed of neither."""
    with pytest.raises(ValueError, match="commit"):
        compare_pygam.check([_machine(), _machine(commit="c9cf714")])


def test_benchmark_table():
    """Every cell is pyGAM divided by origam, with the model and the sample
    count parsed from the scenario name."""
    table = compare_pygam.ratio_table([_machine()], "fit")
    assert table.splitlines() == [
        "| Model | Samples | origam-NumPy speed-up | origam-C speed-up |"
        " origam-NumPy memory saving | origam-C memory saving |",
        "| --- | --- | --- | --- | --- | --- |",
        # time 2.0/0.5 = 4x (NumPy), 2.0/0.25 = 8x (C); memory 100/50 = 2x
        # (NumPy), 100/20 = 5x (C)
        "| Linear | 10k | 4\u00d7 | 8\u00d7 | 2\u00d7 | 5\u00d7 |",
    ]


def test_benchmark_table_gives_the_median_and_the_range():
    """The speed-up depends on the processor: the same commit went from 30x to
    49x on the GitHub runners. Memory does not, and has no range."""
    machines = [_machine(s) for s in (37.04, 35.268, 48.9, 36.0, 29.7)]
    table = compare_pygam.ratio_table(machines, "fit")
    # \u2060 keeps the range on one line in a narrow column
    assert "| 36\u00d7 (30\u2013\u206049) | 2\u00d7 | 5\u00d7 |" in table


def test_benchmark_has_one_table_per_operation():
    """Each one under its title: with one more column for the operation, the
    ranges did not fit in the width of the page."""
    fit, predict = compare_pygam.all_tables([_machine()]).split("\n\n### Predict\n\n")
    assert fit == "### Fit\n\n" + compare_pygam.ratio_table([_machine()], "fit")
    assert predict == compare_pygam.ratio_table([_machine()], "predict")


def test_publish_rewrites_the_blocks_and_nothing_else(tmp_path):
    report, homepage = tmp_path / "benchmarks.md", tmp_path / "README.md"
    page = "Before \u00e9.\n\n<!-- {0}:start -->\nold\n<!-- {0}:end -->\n\nAfter.\n"
    report.write_text(page.format("benchmarks"), encoding="utf-8")
    homepage.write_text(page.format("performance"), encoding="utf-8")
    files = []
    for i, name in enumerate(("AMD EPYC 7763", "AMD EPYC 7763", "Intel Xeon 8370C")):
        files.append(tmp_path / f"machine-{i}.json")
        files[-1].write_text(json.dumps(_machine(processor=name)))
    compare_pygam.publish(files, tmp_path / "benchmarks.csv", report, homepage)
    for path, name in ((report, "benchmarks"), (homepage, "performance")):
        text = path.read_text(encoding="utf-8")
        assert text.startswith(f"Before \u00e9.\n\n<!-- {name}:start -->\n")
        assert text.endswith(f"\n<!-- {name}:end -->\n\nAfter.\n")
        assert "old" not in text
        # what was measured, when and where: the prose around says none of it
        flat = " ".join(text.split())
        assert "`4363526`" in flat and "2027-01-02" in flat
        assert "pyGAM 0.12.0" in flat and "3 GitHub runners" in flat
        assert "pyGAM divided by origam" in flat  # the direction of the ratio
        assert "4\u00d7 | 8\u00d7 | 2\u00d7 | 5\u00d7" in flat
    assert "AMD EPYC 7763 (2), Intel Xeon 8370C (1)" in " ".join(
        report.read_text(encoding="utf-8").split()
    )
    assert "### Predict" in report.read_text(encoding="utf-8")
    assert "###" not in homepage.read_text(encoding="utf-8")  # the fit alone
    assert len((tmp_path / "benchmarks.csv").read_text().splitlines()) == 1 + 3 * 2


def test_the_published_figures_come_from_one_run():
    """publish writes the README, the report and the CSV together. A hand edit,
    or one side of a merge conflict, would show two runs as one."""
    root = compare_pygam.HERE.parent
    blocks = []
    for path, name in (
        ("README.md", "performance"),
        ("docs/benchmarks.md", "benchmarks"),
    ):
        text = (root / path).read_text(encoding="utf-8")
        block = text.split(f"<!-- {name}:start -->\n")[1]
        blocks.append(block.split(f"\n<!-- {name}:end -->")[0])
    homepage, report = blocks
    with open(root / "docs" / "benchmarks.csv", newline="") as fh:
        runs = {(row["commit"], row["date"]) for row in csv.DictReader(fh)}
    assert len(runs) == 1
    ((commit, date),) = runs
    # what: the commit, the date, the version of pyGAM, the number of machines
    what, table = homepage.split("\n\n")
    assert f"`{commit}`" in what and date in what
    assert report.startswith(what) and table in report


def test_measure_gives_each_side_its_own_interpreter(monkeypatch):
    """The kernels are chosen at import time. The file is complete enough to
    be published from another machine."""
    calls = []

    def side(module, quick, **env):
        calls.append((module, quick, env))
        return _machine()["sides"]["c"]

    monkeypatch.setattr(compare_pygam, "_side", side)
    monkeypatch.setattr(compare_pygam.metadata, "version", lambda name: "0.12.0")
    monkeypatch.setenv("GITHUB_SHA", "43635265ae9fc3415d83ea8ee4566f3d19c7ab4d")
    machine = compare_pygam.measure(quick=True)
    assert calls == [
        ("bench_pygam", True, {}),
        ("bench", True, {"ORIGAM_DISABLE_NATIVE": "1"}),
        ("bench", True, {}),
    ]
    assert machine["commit"] == "4363526"
    assert set(machine) == set(_machine())
    compare_pygam.check([machine])


def test_a_side_runs_the_harness():
    results = compare_pygam._side("bench", True, ORIGAM_DISABLE_NATIVE="1")
    assert set(results) == set(bench.SCENARIOS)
    assert set(results["linear_8x20_n1e4"]) == set(bench.OPS)


@pytest.mark.parametrize(
    "raw, name",
    [
        ("AMD EPYC 7763 64-Core Processor", "AMD EPYC 7763"),
        ("Intel(R) Xeon(R) Platinum 8370C CPU @ 2.80GHz", "Intel Xeon Platinum 8370C"),
        ("INTEL(R) XEON(R) PLATINUM 8573C", "INTEL XEON PLATINUM 8573C"),
    ],
)
def test_processor_names_are_shortened(raw, name):
    assert compare_pygam.short_processor(raw) == name
