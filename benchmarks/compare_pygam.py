"""Run the origam and pyGAM harnesses and write the benchmark tracking.

Invoked by benchmarks.yml at every merge to main: docs/benchmarks.csv
gains one row per scenario x op comparing three sides - pyGAM, origam
on the NumPy twins (ORIGAM_DISABLE_NATIVE=1, run in a fresh interpreter
because the kernels are chosen at import time) and origam on the C
kernels - docs/benchmarks.svg draws the last merge's origam-C/pyGAM
and origam-NumPy/pyGAM ratios as a bar chart, and the delimited block
in docs/benchmarks.md embeds it (the history lives in the CSV). The
ratios measured on the ubuntu runners compare merges with each other,
not with the macOS/Accelerate table in docs/benchmarks.md.
"""

import argparse
import csv
import datetime
import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path
from xml.sax.saxutils import escape

COLUMNS = (
    "date",
    "commit",
    "scenario",
    "op",
    "pygam_time_s",
    "numpy_time_s",
    "c_time_s",
    "pygam_over_c",
    "pygam_over_numpy",
    "pygam_mem_mb",
    "numpy_mem_mb",
    "c_mem_mb",
)
# the three-side schema before the pyGAM-baseline ratios; rows written
# before the NumPy column existed are migrated on the next append too
V2_COLUMNS = (
    "date",
    "commit",
    "scenario",
    "op",
    "pygam_time_s",
    "numpy_time_s",
    "c_time_s",
    "pygam_over_c",
    "numpy_over_c",
    "pygam_mem_mb",
    "numpy_mem_mb",
    "c_mem_mb",
)
# the original two-side schema; rows written before the NumPy column
# existed are migrated to v2 on the next append, NumPy cells empty
V1_COLUMNS = (
    "date",
    "commit",
    "scenario",
    "op",
    "pygam_time_s",
    "origam_time_s",
    "ratio_time",
    "pygam_mem_mb",
    "origam_mem_mb",
    "ratio_mem",
)
OPS = ("fit", "gridsearch", "predict", "confidence_intervals")

# the chart: hand-rolled SVG, a chart is not worth a dependency
_BAR_H, _GROUP_GAP, _TOP = 18, 30, 56
_X0, _X1, _TICKS = 170, 600, (1, 2, 5, 10, 20, 50)
_C_COLOR, _NUMPY_COLOR, _TEXT = "#4472c4", "#ed7d31", "#24292f"


def _ratio(a, b):
    return a / b if b else float("inf")


def _rows(date, commit, pygam, numpy_k, origam):
    if pygam.keys() != numpy_k.keys() or pygam.keys() != origam.keys():
        raise ValueError("scenario sets differ between the three sides")
    for scenario, ops in pygam.items():
        if (
            ops.keys() != numpy_k[scenario].keys()
            or ops.keys() != origam[scenario].keys()
        ):
            raise ValueError(f"scenario {scenario}: op sets differ")
        for op, m in ops.items():
            n = numpy_k[scenario][op]
            o = origam[scenario][op]
            yield [
                date,
                commit,
                scenario,
                op,
                m["time_s"],
                n["time_s"],
                o["time_s"],
                f"{_ratio(m['time_s'], o['time_s']):.4g}",
                f"{_ratio(m['time_s'], n['time_s']):.4g}",
                m["peak_mem_mb"],
                n["peak_mem_mb"],
                o["peak_mem_mb"],
            ]


def _migrated_rows(header, rows):
    """Stored rows under the current schema: current rows pass through,
    v1 rows carry the C side over with empty NumPy cells, v2 rows derive
    pygam_over_numpy from the stored times, anything else fails loudly.
    """
    if header == list(COLUMNS):
        return rows
    if header == list(V1_COLUMNS):
        # v1 positions: date, commit, scenario, op, pygam_time_s,
        # origam_time_s, ratio_time, pygam_mem_mb, origam_mem_mb,
        # ratio_mem - the C side lands in c_time_s/c_mem_mb/pygam_over_c,
        # the NumPy cells stay empty, ratio_mem has no counterpart
        return [
            [
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                "",
                row[5],
                row[6],
                "",
                row[7],
                "",
                row[8],
            ]
            for row in rows
        ]
    if header == list(V2_COLUMNS):
        # v2 positions: ..., c_time_s(6), pygam_over_c(7), numpy_over_c(8)
        return [
            [
                row[0],
                row[1],
                row[2],
                row[3],
                row[4],
                row[5],
                row[6],
                row[7],
                _py_over_np(row[4], row[5]),
                row[9],
                row[10],
                row[11],
            ]
            for row in rows
        ]
    raise ValueError(f"unrecognized benchmarks.csv header: {header}")


def _py_over_np(pygam_time, numpy_time):
    """The pyGAM/NumPy ratio for a stored v2 row; '' when NumPy was not
    measured.
    """
    if not numpy_time:
        return ""
    return f"{float(pygam_time) / float(numpy_time):.4g}"


def _stored_rows(path):
    if not path.exists():
        return []
    with open(path, newline="") as fh:
        reader = csv.reader(fh)
        header = next(reader, None)
        if header is None:
            raise ValueError(f"empty benchmarks.csv: {path}")
        return _migrated_rows(header, list(reader))


def write_csv(path, date, commit, pygam, numpy_k, origam):
    """The tracking CSV holding this merge's rows alone."""
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(_rows(date, commit, pygam, numpy_k, origam))


def append_csv(path, date, commit, pygam, numpy_k, origam):
    """Existing rows kept (migrated to the current schema if needed),
    this merge's rows appended below them.
    """
    path = Path(path)
    old = _stored_rows(path)
    with open(path, "w", newline="") as fh:
        writer = csv.writer(fh, lineterminator="\n")
        writer.writerow(COLUMNS)
        writer.writerows(old)
        writer.writerows(_rows(date, commit, pygam, numpy_k, origam))


def _x(v, log_min, log_max):
    return _X0 + (math.log10(v) - log_min) / (log_max - log_min) * (_X1 - _X0)


def write_svg(path, merges, kind="time"):
    """The last merge's gap as a horizontal bar chart, log scale, bars
    drawn from the pyGAM baseline at 1. The time kind draws origam-C
    and origam-NumPy speedups; the memory kind draws how many times
    pyGAM's peak memory exceeds each build's. Bars are annotated; a
    merge without NumPy data draws no NumPy bars.
    """
    label, pygam, numpy_k = merges[-1]
    if kind == "memory":
        title = "pyGAM peak memory relative to origam"
        legend_c, legend_numpy = "vs C kernels", "vs NumPy twins"
    else:
        title = "faster than pyGAM"
        legend_c, legend_numpy = "origam-C/pyGAM", "origam-NumPy/pyGAM"
    measured = [
        r for side in (pygam, numpy_k) for r in side.values() if 0 < r < float("inf")
    ]
    log_min, log_max = math.log10(0.5), math.log10(max(measured, default=2) * 1.25)
    base = _x(1.0, log_min, log_max)

    def bar(y, ratio, color):
        if not 0 < ratio < float("inf"):
            return ""
        x = _x(ratio, log_min, log_max)
        return (
            f'<rect x="{base:.1f}" y="{y}" width="{max(x - base, 2):.1f}" '
            f'height="{_BAR_H}" fill="{color}"/>'
            f'<text x="{x + 6:.1f}" y="{y + _BAR_H - 5}" font-size="12" '
            f'fill="{_TEXT}">{ratio:.4g}\u00d7</text>'
        )

    legend = [
        f'<rect x="{_X1 - 230}" y="20" width="12" height="12" fill="{_C_COLOR}"/>'
        f'<text x="{_X1 - 212}" y="30" font-size="12" fill="{_TEXT}">'
        f"{legend_c}</text>",
        f'<rect x="{_X1 - 110}" y="20" width="12" height="12" fill="{_NUMPY_COLOR}"/>'
        f'<text x="{_X1 - 92}" y="30" font-size="12" fill="{_TEXT}">'
        f"{legend_numpy}</text>",
    ]
    rows = []
    top = _TOP
    for op in OPS:
        rows.append(
            f'<text x="{_X0 - 10}" y="{top + _BAR_H + 3}" font-size="12" '
            f'text-anchor="end" fill="{_TEXT}">{op}</text>'
        )
        if op in pygam:
            rows.append(bar(top, pygam[op], _C_COLOR))
        top += _BAR_H
        if op in numpy_k:
            rows.append(bar(top, numpy_k[op], _NUMPY_COLOR))
        top += _BAR_H + _GROUP_GAP
    height = top - _GROUP_GAP + 30
    ticks = [
        f'<line x1="{_x(t, log_min, log_max):.1f}" y1="{_TOP - 10}" '
        f'x2="{_x(t, log_min, log_max):.1f}" y2="{height - 24}" '
        f'stroke="#d0d7de"/>'
        f'<text x="{_x(t, log_min, log_max):.1f}" y="{height - 8}" font-size="11" '
        f'text-anchor="middle" fill="{_TEXT}">{t}</text>'
        for t in _TICKS
        if log_min <= math.log10(t) <= log_max
    ]
    svg = (
        f'<svg xmlns="http://www.w3.org/2000/svg" width="{_X1 + 40}" '
        f'height="{height}" viewBox="0 0 {_X1 + 40} {height}">'
        f'<rect width="100%" height="100%" fill="#ffffff"/>'
        f'<text x="10" y="26" font-size="13" fill="{_TEXT}">'
        f"{title} (log scale), merge {escape(label)}</text>"
        + "".join(legend)
        + f'<line x1="{base:.1f}" y1="{_TOP - 10}" x2="{base:.1f}" '
        f'y2="{height - 24}" stroke="{_TEXT}"/>'
        f'<text x="{base:.1f}" y="{_TOP - 16}" font-size="11" '
        f'text-anchor="middle" fill="{_TEXT}">pygam = 1</text>'
        + "".join(ticks)
        + "".join(rows)
        + "</svg>\n"
    )
    path.write_text(svg, encoding="utf-8")


def readme_block(merges, pygam_version, svg_ref, memory_svg_ref, table):
    """The delimited benchmarks block in docs/benchmarks.md, owned and
    regenerated by the bot: the two charts (time and memory) plus the
    last merge's generated tables. The pyGAM version comes from the
    imported package, so the report cannot drift from the benchmark
    environment.
    """
    label = merges[-1][0]
    lines = [
        "<!-- benchmarks:start -->",
        "origam-C and origam-NumPy measured against pyGAM",
        f"{pygam_version}, baseline 1.0, at merge {label}, on the ubuntu",
        "runners (best of 3, `OPENBLAS_NUM_THREADS=1`): the ratios are",
        "pyGAM's time (resp. peak memory) divided by origam's - above 1,",
        "origam is faster (resp. leaner). Runner ratios compare merges",
        "with each other.",
        "",
        "### Execution performance",
        "",
        f"![speedup]({svg_ref})",
        "",
        table,
        "",
        "### Peak memory",
        "",
        f"![memory]({memory_svg_ref})",
        "",
        "History: `benchmarks.csv`, one row per scenario x op per",
        "merge.",
        "<!-- benchmarks:end -->",
    ]
    return "\n".join(lines)


def merges_from_csv(path):
    """The last merges as (label, pygam ratios, numpy ratios) with the
    mean per operation read off the CSV; merges measured before the
    NumPy column have empty NumPy ratios. Expects the current schema -
    call it only after append_csv has rewritten the file.
    """
    groups = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"unrecognized benchmarks.csv header: {reader.fieldnames}")
        for row in reader:
            label = f"{row['date']} {row['commit']}"
            sides = groups.setdefault(label, {})
            for column, side in (
                ("pygam_over_c", "pygam"),
                ("pygam_over_numpy", "numpy"),
            ):
                value = (row.get(column) or "").strip()
                if value:
                    sides.setdefault(side, {}).setdefault(row["op"], []).append(
                        float(value)
                    )
    merges = [
        (
            label,
            {op: sum(v) / len(v) for op, v in sides.get("pygam", {}).items()},
            {op: sum(v) / len(v) for op, v in sides.get("numpy", {}).items()},
        )
        for label, sides in groups.items()
    ]
    return merges[-5:]


def _grouped_rows(path):
    """The CSV's rows grouped by merge label, in file order."""
    groups = {}
    with open(path, newline="") as fh:
        reader = csv.DictReader(fh)
        if reader.fieldnames != list(COLUMNS):
            raise ValueError(f"unrecognized benchmarks.csv header: {reader.fieldnames}")
        for row in reader:
            groups.setdefault(f"{row['date']} {row['commit']}", []).append(row)
    return list(groups.items())


def _mean(values):
    values = list(values)
    return sum(values) / len(values)


def memory_ratios_from_csv(path):
    """The last merges as (label, pyGAM-memory-over-C ratios,
    pyGAM-memory-over-NumPy ratios), mean per operation: above 1, the
    C build or the NumPy twins used less peak memory than pyGAM.
    """
    merges = []
    for label, rows in _grouped_rows(path)[-5:]:
        per_op = {}
        for row in rows:
            per_op.setdefault(row["op"], []).append(row)
        over_c, over_numpy = {}, {}
        for op, op_rows in per_op.items():
            over_c[op] = _mean(
                float(r["pygam_mem_mb"]) / float(r["c_mem_mb"]) for r in op_rows
            )
            numpy_rows = [r for r in op_rows if r["numpy_mem_mb"]]
            if numpy_rows:
                over_numpy[op] = _mean(
                    float(r["pygam_mem_mb"]) / float(r["numpy_mem_mb"])
                    for r in numpy_rows
                )
        merges.append((label, over_c, over_numpy))
    return merges


def _scenario_meta(scenario):
    """('Linear', '10k') out of 'linear_8x20_n1e4'."""
    model, _, rest = scenario.partition("_")
    samples = {"1e+04": "10k", "1e+05": "100k"}.get(
        f"{float(rest.rsplit('n', 1)[1]):.0e}"
    )
    return model.capitalize(), samples


def benchmarks_table(path):
    """The last merge's rows as a markdown table: the times, the speedups
    (pyGAM time over origam time), the peak memories and the memory
    savings (pyGAM memory over origam memory) - means over the group's
    rows, the model and sample count parsed from the scenario name.
    """
    _, rows = _grouped_rows(path)[-1]
    per_op = {}
    for row in rows:
        per_op.setdefault((row["scenario"], row["op"]), []).append(row)
    lines = [
        "| Operation | Model | Samples | pyGAM (s) | origam-NumPy (s) |"
        " origam-C (s) | pyGAM/C | pyGAM/NumPy | pyGAM (MB) | NumPy (MB)"
        " | C (MB) | saving vs C | saving vs NumPy |",
        "|---" * 13 + "|",
    ]
    for scenario, op in sorted(per_op):
        op_rows = per_op[(scenario, op)]
        model, samples = _scenario_meta(scenario)

        def mean(column, _rows=op_rows):
            return _mean(float(r[column]) for r in _rows)

        def num(value):
            return f"{value:.3f}".rstrip("0").rstrip(".")

        lines.append(
            f"| {op.capitalize()} | {model} | {samples} | {num(mean('pygam_time_s'))} |"
            f" {num(mean('numpy_time_s'))} | {num(mean('c_time_s'))} |"
            f" {mean('pygam_time_s') / mean('c_time_s'):.4g} |"
            f" {mean('pygam_time_s') / mean('numpy_time_s'):.4g} |"
            f" {num(mean('pygam_mem_mb'))} | {num(mean('numpy_mem_mb'))} | {num(mean('c_mem_mb'))} |"
            f" {mean('pygam_mem_mb') / mean('c_mem_mb'):.4g} |"
            f" {mean('pygam_mem_mb') / mean('numpy_mem_mb'):.4g} |"
        )
    return "\n".join(lines)


def _numpy_pass(quick=False, repeats=None):
    """The NumPy-twin pass: the kernels are chosen at import time, so
    this side runs bench.py in a fresh interpreter with the native
    extension disabled.
    """
    with tempfile.NamedTemporaryFile(suffix=".json", delete=False) as fh:
        out = Path(fh.name)
    cmd = [
        sys.executable,
        str(Path(__file__).resolve().parent / "bench.py"),
        "--json",
        str(out),
    ]
    if quick:
        cmd.append("--quick")
    if repeats is not None:
        cmd += ["--repeats", str(repeats)]
    env = os.environ | {"ORIGAM_DISABLE_NATIVE": "1"}
    try:
        subprocess.run(cmd, check=True, env=env)  # noqa: S603 - fixed argv, no input
        return json.loads(out.read_text())
    finally:
        out.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--csv", type=Path, default=Path("docs/benchmarks.csv"))
    parser.add_argument("--svg", type=Path, default=Path("docs/benchmarks.svg"))
    parser.add_argument("--readme", type=Path, default=Path("docs/benchmarks.md"))
    parser.add_argument("--quick", action="store_true")
    parser.add_argument("--repeats", type=int, default=None)
    args = parser.parse_args()

    import bench
    import bench_pygam
    import pygam

    date = datetime.date.today().isoformat()
    # GITHUB_SHA is set by Actions; locally fall back to git itself
    commit = os.environ.get("GITHUB_SHA", "")[:7]
    if not commit:
        git = shutil.which("git")
        commit = subprocess.check_output(  # noqa: S603 - fixed argv, no input
            [git, "rev-parse", "--short", "HEAD"], text=True
        ).strip()
    pygam_results = bench_pygam.run(quick=args.quick, repeats=args.repeats)
    numpy_results = _numpy_pass(quick=args.quick, repeats=args.repeats)
    origam_results = bench.run(quick=args.quick, repeats=args.repeats)
    append_csv(args.csv, date, commit, pygam_results, numpy_results, origam_results)
    merges = merges_from_csv(args.csv)
    write_svg(args.svg, merges)
    memory_merges = memory_ratios_from_csv(args.csv)
    memory_svg = args.svg.with_stem(args.svg.stem + "-memory")
    write_svg(memory_svg, memory_merges, kind="memory")
    block = readme_block(
        merges,
        pygam_version=pygam.__version__,
        svg_ref=Path(os.path.relpath(args.svg, args.readme.parent)).as_posix(),
        memory_svg_ref=Path(os.path.relpath(memory_svg, args.readme.parent)).as_posix(),
        table=benchmarks_table(args.csv),
    )
    text = args.readme.read_text()
    start = text.index("<!-- benchmarks:start -->")
    end = text.index("<!-- benchmarks:end -->") + len("<!-- benchmarks:end -->")
    args.readme.write_text(text[:start] + block + text[end:])
    print(
        f"{args.csv}, {args.svg}, {memory_svg.name} and the"
        f" docs/benchmarks.md block updated for {date} {commit}"
    )


if __name__ == "__main__":
    main()
