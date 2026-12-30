"""Run the origam and pyGAM harnesses and write the benchmark tracking.

Invoked by benchmarks.yml at every merge to main: docs/benchmarks.csv
gains one row per scenario x op comparing three sides - pyGAM, origam
on the NumPy twins (ORIGAM_DISABLE_NATIVE=1, run in a fresh interpreter
because the kernels are chosen at import time) and origam on the C
kernels - and the delimited block in docs/benchmarks.md renders the
last merges as a table of median ratios: origam-NumPy and origam-C
speed-ups and memory savings against pyGAM (the history lives in the
CSV). One merge alone follows the CPU of the runner that it was given.
"""

import argparse
import csv
import datetime
import json
import os
import shutil
import statistics
import subprocess
import sys
import tempfile
from pathlib import Path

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
MERGES = 10  # merges behind each median of the tables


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


def readme_block(merge_label, pygam_version, table):
    """The delimited benchmarks block in docs/benchmarks.md, owned and
    regenerated by the bot: the caveat line plus the ratio table of the
    last merges (origam-NumPy and origam-C speed-ups and memory savings
    against pyGAM). The pyGAM version comes from the imported package, so the
    report cannot drift from the benchmark environment.
    """
    lines = [
        "<!-- benchmarks:start -->",
        "origam-C and origam-NumPy measured against pyGAM",
        f"{pygam_version}, baseline 1.0, medians of the last {MERGES} code",
        f"merges up to {merge_label}, on the",
        "ubuntu runners (best of 3, `OPENBLAS_NUM_THREADS=1`): every cell",
        "is pyGAM divided by origam - a speed-up above 1\u00d7 means origam is",
        "faster, a memory saving above 1\u00d7 means origam is leaner. Runner",
        "ratios compare merges with each other.",
        "",
        table,
        "",
        "History: `benchmarks.csv`, one row per scenario x op per",
        "merge.",
        "<!-- benchmarks:end -->",
    ]
    return "\n".join(lines)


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


def _recent_rows(path):
    """The complete rows of the last merges."""
    rows = [row for _, group in _grouped_rows(path)[-MERGES:] for row in group]
    return [row for row in rows if all(row[column] for column in COLUMNS)]


def _scenario_meta(scenario):
    """('Linear', '10k') out of 'linear_8x20_n1e4'."""
    model, _, rest = scenario.partition("_")
    samples = {"1e+04": "10k", "1e+05": "100k"}.get(
        f"{float(rest.rsplit('n', 1)[1]):.0e}", rest.rsplit("n", 1)[1]
    )
    return model.capitalize(), samples


def _speedup(ratios):
    """The median pyGAM-over-origam ratio, with two significant digits: the
    runners do not support a third. Above 1× origam is faster (time) or
    leaner (memory).
    """
    return f"{float(f'{statistics.median(ratios):.2g}'):g}\u00d7"


def benchmarks_table(path, operation=None):
    """The last merges as a markdown ratio table: per operation, the
    origam-NumPy and origam-C speed-ups (pyGAM time over origam time) and
    memory savings (pyGAM peak memory over origam peak memory) - medians
    over the merges, the model and sample count parsed from the
    scenario name. Every cell is pyGAM divided by origam, so above 1\u00d7
    origam is the faster (resp. leaner) side. operation='fit' renders
    the fit rows only, without the Operation column - the homepage
    table's shape.
    """
    per_op = {}
    for row in _recent_rows(path):
        per_op.setdefault((row["scenario"], row["op"]), []).append(row)
    if operation is not None:
        per_op = {
            (scenario, op): op_rows
            for (scenario, op), op_rows in per_op.items()
            if op == operation
        }
    show_operation = operation is None
    lines = [
        ("| Operation | Model | Samples |" if show_operation else "| Model | Samples |")
        + " origam-NumPy speed-up |"
        " origam-C speed-up | origam-NumPy memory saving |"
        " origam-C memory saving |",
        "|---" * (7 if show_operation else 6) + "|",
    ]
    for scenario, op in sorted(per_op):
        op_rows = per_op[(scenario, op)]
        model, samples = _scenario_meta(scenario)

        def cell(side, unit, _rows=op_rows):
            pairs = [(r[f"pygam_{unit}"], r[f"{side}_{unit}"]) for r in _rows]
            return _speedup(float(a) / float(b) for a, b in pairs)

        prefix = (
            f"| {op.replace('_', ' ').capitalize()} | {model} | {samples} |"
            if show_operation
            else f"| {model} | {samples} |"
        )
        lines.append(
            prefix + f" {cell('numpy', 'time_s')} | {cell('c', 'time_s')} |"
            f" {cell('numpy', 'mem_mb')} | {cell('c', 'mem_mb')} |"
        )
    return "\n".join(lines)


def homepage_block(merge_label, pygam_version, table):
    """The README's delimited performance block, regenerated by the bot
    at every merge: the caveat line plus the generated fit table. The
    pyGAM version comes from the imported package, so the homepage
    numbers can never drift from the benchmark environment.
    """
    lines = [
        "<!-- performance:start -->",
        "Every cell is pyGAM divided by origam - above 1\u00d7, origam is the",
        "faster (resp. leaner) side. Timing = best of 3 wall clock; memory =",
        "Python/NumPy tracked peak allocated memory (`tracemalloc`, not",
        "total process RSS). `OPENBLAS_NUM_THREADS=1`,",
        f"pyGAM {pygam_version}, medians of the last {MERGES} code merges up to",
        f"{merge_label}. Full history:",
        "`docs/benchmarks.csv`; the per-operation detail lives in",
        "[docs/benchmarks.md](docs/benchmarks.md).",
        "",
        table,
        "<!-- performance:end -->",
    ]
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
    parser.add_argument("--readme", type=Path, default=Path("docs/benchmarks.md"))
    parser.add_argument("--homepage", type=Path, default=Path("README.md"))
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
    merge_label = _grouped_rows(args.csv)[-1][0]
    block = readme_block(merge_label, pygam.__version__, benchmarks_table(args.csv))
    text = args.readme.read_text()
    start = text.index("<!-- benchmarks:start -->")
    end = text.index("<!-- benchmarks:end -->") + len("<!-- benchmarks:end -->")
    args.readme.write_text(text[:start] + block + text[end:])
    homepage = homepage_block(
        merge_label, pygam.__version__, benchmarks_table(args.csv, operation="fit")
    )
    text = args.homepage.read_text()
    start = text.index("<!-- performance:start -->")
    end = text.index("<!-- performance:end -->") + len("<!-- performance:end -->")
    args.homepage.write_text(text[:start] + homepage + text[end:])
    print(f"{args.csv}, {args.readme} and {args.homepage} updated for {date} {commit}")


if __name__ == "__main__":
    main()
