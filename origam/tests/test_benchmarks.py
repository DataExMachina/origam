"""Benchmark harness contract tests (M3-00, #99, #471).

The harness is dev tooling under benchmarks/; these tests pin its
structure so later M3 tasks can rely on its output shape.
"""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "benchmarks"))

import bench  # noqa: E402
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
    from compare_pygam import OPS as tracking_ops

    assert tracking_ops == tuple(bench.OPS)  # the README columns follow bench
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


def test_benchmark_tracking_csv(tmp_path):
    """One row per scenario x op per merge: date, commit, the three
    sides (pygam, origam-NumPy, origam-C) and the ratios against pyGAM -
    appended at every merge to docs/benchmarks.csv."""
    from compare_pygam import write_csv

    pygam = {
        "linear_8x20_n1e4": {
            "fit": {"time_s": 2.0, "peak_mem_mb": 120.0},
            "predict": {"time_s": 0.4, "peak_mem_mb": 10.0},
        },
        "poisson_8x20_n1e5": {
            "fit": {"time_s": 3.0, "peak_mem_mb": 200.0},
            "predict": {"time_s": 0.6, "peak_mem_mb": 20.0},
        },
    }
    numpy_k = {
        "linear_8x20_n1e4": {
            "fit": {"time_s": 0.9, "peak_mem_mb": 60.0},
            "predict": {"time_s": 0.3, "peak_mem_mb": 9.0},
        },
        "poisson_8x20_n1e5": {
            "fit": {"time_s": 2.5, "peak_mem_mb": 140.0},
            "predict": {"time_s": 0.5, "peak_mem_mb": 15.0},
        },
    }
    origam = {
        "linear_8x20_n1e4": {
            "fit": {"time_s": 0.5, "peak_mem_mb": 40.0},
            "predict": {"time_s": 0.2, "peak_mem_mb": 8.0},
        },
        "poisson_8x20_n1e5": {
            "fit": {"time_s": 1.5, "peak_mem_mb": 80.0},
            "predict": {"time_s": 0.1, "peak_mem_mb": 6.0},
        },
    }
    out = tmp_path / "benchmarks.csv"
    write_csv(out, "2026-12-28", "9460002", pygam, numpy_k, origam)
    assert out.read_text() == (
        "date,commit,scenario,op,pygam_time_s,numpy_time_s,c_time_s,"
        "pygam_over_c,pygam_over_numpy,pygam_mem_mb,numpy_mem_mb,c_mem_mb\n"
        "2026-12-28,9460002,linear_8x20_n1e4,fit,2.0,0.9,0.5,4,2.222,"
        "120.0,60.0,40.0\n"
        "2026-12-28,9460002,linear_8x20_n1e4,predict,0.4,0.3,0.2,2,1.333,"
        "10.0,9.0,8.0\n"
        "2026-12-28,9460002,poisson_8x20_n1e5,fit,3.0,2.5,1.5,2,1.2,"
        "200.0,140.0,80.0\n"
        "2026-12-28,9460002,poisson_8x20_n1e5,predict,0.6,0.5,0.1,6,1.2,"
        "20.0,15.0,6.0\n"
    )


def test_benchmark_csv_migrates_v1_rows(tmp_path):
    """Old files keep their rows under the current schema, header
    rewritten: v1 (pygam vs origam-C) carries the C side over with empty
    NumPy cells; v2 rows derive pygam_over_numpy from the stored times."""
    from compare_pygam import append_csv

    v1 = (
        "date,commit,scenario,op,pygam_time_s,origam_time_s,ratio_time,"
        "pygam_mem_mb,origam_mem_mb,ratio_mem\n"
        "2026-12-28,1de1b65,linear_8x20_n1e4,fit,0.279,0.0392,7.125,"
        "99.8,7.38,13.52\n"
    )
    out = tmp_path / "benchmarks.csv"
    out.write_text(v1)
    one = {"linear_8x20_n1e4": {"fit": {"time_s": 2.0, "peak_mem_mb": 120.0}}}
    numpy_k = {"linear_8x20_n1e4": {"fit": {"time_s": 0.9, "peak_mem_mb": 60.0}}}
    origam = {"linear_8x20_n1e4": {"fit": {"time_s": 0.5, "peak_mem_mb": 40.0}}}
    append_csv(out, "2026-12-29", "abc1234", one, numpy_k, origam)
    assert out.read_text() == (
        "date,commit,scenario,op,pygam_time_s,numpy_time_s,c_time_s,"
        "pygam_over_c,pygam_over_numpy,pygam_mem_mb,numpy_mem_mb,c_mem_mb\n"
        "2026-12-28,1de1b65,linear_8x20_n1e4,fit,0.279,,0.0392,7.125,,"
        "99.8,,7.38\n"
        "2026-12-29,abc1234,linear_8x20_n1e4,fit,2.0,0.9,0.5,4,2.222,"
        "120.0,60.0,40.0\n"
    )

    v2 = (
        "date,commit,scenario,op,pygam_time_s,numpy_time_s,c_time_s,"
        "pygam_over_c,numpy_over_c,pygam_mem_mb,numpy_mem_mb,c_mem_mb\n"
        "2026-12-28,67f64b5,linear_8x20_n1e4,fit,0.2664,0.0513,0.03687,"
        "7.226,1.391,99.8,10.05,7.38\n"
    )
    out.write_text(v2)
    append_csv(out, "2026-12-29", "abc1234", one, numpy_k, origam)
    assert out.read_text() == (
        "date,commit,scenario,op,pygam_time_s,numpy_time_s,c_time_s,"
        "pygam_over_c,pygam_over_numpy,pygam_mem_mb,numpy_mem_mb,c_mem_mb\n"
        "2026-12-28,67f64b5,linear_8x20_n1e4,fit,0.2664,0.0513,0.03687,"
        "7.226,5.193,99.8,10.05,7.38\n"
        "2026-12-29,abc1234,linear_8x20_n1e4,fit,2.0,0.9,0.5,4,2.222,"
        "120.0,60.0,40.0\n"
    )


def test_benchmark_tracking_csv_rejects_mismatched_sides(tmp_path):
    """A scenario measured on one side only would silently bias every
    ratio - refused."""
    from compare_pygam import write_csv

    one = {"linear_8x20_n1e4": {"fit": {"time_s": 1.0, "peak_mem_mb": 1.0}}}
    other = {"poisson_8x20_n1e5": {"fit": {"time_s": 1.0, "peak_mem_mb": 1.0}}}
    with pytest.raises(ValueError, match="scenario"):
        write_csv(tmp_path / "benchmarks.csv", "2026-12-27", "9306469", one, one, other)


def test_benchmark_csv_appends_one_group_per_merge(tmp_path):
    """The tracking CSV keeps every merge's rows: the second merge is
    appended below the first, header written once."""
    from compare_pygam import append_csv, write_csv

    one = {"linear_8x20_n1e4": {"fit": {"time_s": 2.0, "peak_mem_mb": 120.0}}}
    numpy_one = {"linear_8x20_n1e4": {"fit": {"time_s": 0.9, "peak_mem_mb": 60.0}}}
    origam = {"linear_8x20_n1e4": {"fit": {"time_s": 0.5, "peak_mem_mb": 40.0}}}
    two = {"linear_8x20_n1e4": {"fit": {"time_s": 1.9, "peak_mem_mb": 118.0}}}
    numpy_two = {"linear_8x20_n1e4": {"fit": {"time_s": 0.95, "peak_mem_mb": 59.0}}}
    out = tmp_path / "benchmarks.csv"
    write_csv(out, "2026-12-27", "9306469", one, numpy_one, origam)
    append_csv(out, "2026-12-28", "486740e", two, numpy_two, origam)
    assert out.read_text() == (
        "date,commit,scenario,op,pygam_time_s,numpy_time_s,c_time_s,"
        "pygam_over_c,pygam_over_numpy,pygam_mem_mb,numpy_mem_mb,c_mem_mb\n"
        "2026-12-27,9306469,linear_8x20_n1e4,fit,2.0,0.9,0.5,4,2.222,"
        "120.0,60.0,40.0\n"
        "2026-12-28,486740e,linear_8x20_n1e4,fit,1.9,0.95,0.5,3.8,2,"
        "118.0,59.0,40.0\n"
    )


def test_benchmark_csv_fails_loudly_on_empty_or_unknown_file(tmp_path):
    """An empty or unrecognized stored CSV is a data-integrity problem -
    refused instead of silently rewritten."""
    from compare_pygam import append_csv

    one = {"linear_8x20_n1e4": {"fit": {"time_s": 2.0, "peak_mem_mb": 120.0}}}
    origam = {"linear_8x20_n1e4": {"fit": {"time_s": 0.5, "peak_mem_mb": 40.0}}}
    out = tmp_path / "benchmarks.csv"
    out.write_text("")
    with pytest.raises(ValueError, match="empty"):
        append_csv(out, "2026-12-28", "486740e", one, one, origam)
    out.write_text("a,b,c\n1,2,3\n")
    with pytest.raises(ValueError, match="unrecognized"):
        append_csv(out, "2026-12-28", "486740e", one, one, origam)


def test_benchmark_block_reader_rejects_unknown_header(tmp_path):
    """merges_from_csv expects the current schema - refuse anything
    else instead of rendering an empty chart."""
    from compare_pygam import merges_from_csv

    out = tmp_path / "benchmarks.csv"
    out.write_text("a,b,c\n1,2,3\n")
    with pytest.raises(ValueError, match="unrecognized"):
        merges_from_csv(out)


def test_benchmark_chart_svg(tmp_path):
    """The chart shows the last merge's gap as horizontal bars per
    operation - one origam-C/pyGAM and one origam-NumPy/pyGAM bar each,
    log scale, the pyGAM baseline labeled, every bar value annotated. A
    merge without NumPy data gets no NumPy bars, and a hostile merge
    label cannot break the XML. Hand-rolled SVG, no dependency."""
    from compare_pygam import write_svg

    merges = [
        (
            "2026-12-28 9460002",
            {
                "fit": 14.2,
                "gridsearch": 9.8,
                "predict": 3.1,
                "confidence_intervals": 2.9,
            },
            {"fit": 2.3, "gridsearch": 4.1},
        ),
        (
            "2026-12-29 abc1234",
            {
                "fit": 13.9,
                "gridsearch": 10.1,
                "predict": 3.0,
                "confidence_intervals": 3.0,
            },
            {
                "fit": 2.3,
                "gridsearch": 4.1,
                "predict": 1.6,
                "confidence_intervals": 1.4,
            },
        ),
    ]
    out = tmp_path / "benchmarks.svg"
    write_svg(out, merges)
    import xml.etree.ElementTree as ET

    root = ET.parse(out)  # noqa: S314 - parsing our own generated SVG
    root = root.getroot()
    local = lambda e: e.tag.rpartition("}")[2]
    texts = " ".join(e.text or "" for e in root.iter() if local(e) == "text")
    rects = [e for e in root.iter() if local(e) == "rect"]
    assert "9460002" not in texts  # the chart shows the last merge only
    assert "abc1234" in texts
    for op in ("fit", "gridsearch", "predict", "confidence_intervals"):
        assert op in texts
    assert "pygam = 1" in texts  # the baseline is labeled
    assert "origam-C/pyGAM" in texts and "origam-NumPy/pyGAM" in texts
    for value in ("13.9", "10.1", "2.3", "4.1"):  # both sides, annotated
        assert value in texts
    for gone in ("14.2", "9.8"):  # earlier merges not drawn
        assert gone not in texts
    # 8 data bars (height 18) for the last merge + 2 legend swatches (12)
    filled = [r for r in rects if r.get("fill") not in (None, "#ffffff")]
    assert len([r for r in filled if r.get("height") == "18"]) == 8
    assert len([r for r in filled if r.get("height") == "12"]) == 2
    assert out.read_bytes().endswith(
        b"</svg>\n"
    )  # one trailing newline: the end-of-file hook requires it

    # a merge measured before the NumPy column existed: pyGAM bars only
    pre_numpy = [
        (
            "2026-12-26 1111111",
            {
                "fit": 14.2,
                "gridsearch": 9.8,
                "predict": 3.1,
                "confidence_intervals": 2.9,
            },
            {},
        )
    ]
    write_svg(out, pre_numpy)
    root = ET.parse(out).getroot()  # noqa: S314 - parsing our own SVG
    filled = [e for e in root.iter() if local(e) == "rect" and e.get("height") == "18"]
    assert len(filled) == 4

    # a hostile merge label must stay inert text, not markup
    hostile = [('</text><script>x</script><text x="', {"fit": 2.0}, {"fit": 1.5})]
    write_svg(out, hostile)
    root = ET.parse(out).getroot()  # noqa: S314 - parsing our own SVG
    assert not [e for e in root.iter() if local(e) == "script"]
    texts = " ".join(e.text or "" for e in root.iter() if local(e) == "text")
    assert "</text>" in texts  # the label arrived escaped, as text


def test_benchmark_readme_block():
    """The benchmarks page exposes the two generated charts (time and
    memory) plus the generated measurement table inside the delimited
    block the bot owns and regenerates - the history lives in the
    CSV."""
    from compare_pygam import readme_block

    block = readme_block(
        [
            (
                "2026-12-28 9460002",
                {"fit": 14.2, "gridsearch": 9.8, "predict": 3.1},
                {"fit": 2.3, "gridsearch": 4.1},
            )
        ],
        pygam_version="0.12.0",
        svg_ref="docs/benchmarks.svg",
        memory_svg_ref="docs/benchmarks-memory.svg",
        table="| Operation | Model | Samples |\n|---|\n| Fit | Linear | 10k |",
    )
    assert block.startswith("<!-- benchmarks:start -->\n")
    assert block.endswith("<!-- benchmarks:end -->")
    assert "![speedup](docs/benchmarks.svg)" in block
    assert "![memory](docs/benchmarks-memory.svg)" in block
    assert "| Fit | Linear | 10k |" in block  # the generated table
    assert "9460002" in block  # which merge the chart shows
    assert (
        "against pyGAM" in block and "0.12.0" in block
    )  # the measured version, from the import
    assert "baseline 1.0" in block  # pyGAM is the reference
    assert "ubuntu" in block  # the caveat: runner ratios
    assert "benchmarks.csv" in block  # where the history lives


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


def test_benchmark_memory_ratios_and_tables(tmp_path):
    """The CI CSV carries peak memory per side: the memory reader turns
    it into the same per-operation ratio shape as the time reader
    (pyGAM memory over origam memory - above 1 = origam used less), and
    the table builder renders the last merge's rows with the model and
    sample count parsed from the scenario name."""
    from compare_pygam import benchmarks_table, memory_ratios_from_csv, write_csv

    pygam = {"linear_8x20_n1e4": {"fit": {"time_s": 2.0, "peak_mem_mb": 100.0}}}
    numpy_k = {"linear_8x20_n1e4": {"fit": {"time_s": 0.5, "peak_mem_mb": 50.0}}}
    origam = {"linear_8x20_n1e4": {"fit": {"time_s": 0.25, "peak_mem_mb": 20.0}}}
    out = tmp_path / "benchmarks.csv"
    write_csv(out, "2026-12-28", "9460002", pygam, numpy_k, origam)

    memory = memory_ratios_from_csv(out)
    assert memory[-1][0] == "2026-12-28 9460002"
    assert memory[-1][1] == {"fit": 5.0}  # pyGAM used 5x the C build's memory
    assert memory[-1][2] == {"fit": 2.0}  # ... and 2x the NumPy twins'

    table = benchmarks_table(out)
    assert "| Operation | Model | Samples |" in table
    assert "| Fit | Linear | 10k |" in table
    assert "| 2 | 0.5 | 0.25 |" in table  # at most 3 decimals
    assert "| 8 |" in table and "| 4 |" in table  # the time speedups vs C and NumPy
    assert "| 100 | 50 | 20 |" in table  # the memory columns
    assert "| 5 |" in table and "| 2 |" in table  # the memory savings
