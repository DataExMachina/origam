"""Compare origam with pyGAM, and write the tables of the documentation.

    python benchmarks/compare_pygam.py measure machine.json    # on each machine
    python benchmarks/compare_pygam.py publish machine-*.json  # once, anywhere

"measure" times the same operations on pyGAM, on origam with its NumPy
kernels and on origam with its C kernels. "publish" writes docs/benchmarks.csv
and the marked blocks of docs/benchmarks.md and README.md: the median of the
machines and their range, because a speed-up depends on the processor.

The workflow benchmarks.yml runs both when it is started by hand.
"""

import argparse
import collections
import csv
import datetime
import json
import os
import platform
import re
import shutil
import statistics
import subprocess
import sys
import textwrap
from importlib import metadata
from pathlib import Path

HERE = Path(__file__).resolve().parent
COLUMNS = (
    "date",
    "commit",
    "machine",
    "processor",
    "scenario",
    "op",
    "pygam_time_s",
    "numpy_time_s",
    "c_time_s",
    "pygam_mem_mb",
    "numpy_mem_mb",
    "c_mem_mb",
)
SIDES = ("pygam", "numpy", "c")


def _side(module, quick, **env):
    """One side in its own interpreter: the kernels are chosen at import time."""
    code = f"import json, {module}; print(json.dumps({module}.run(quick={quick})))"
    done = subprocess.run(  # noqa: S603 - fixed argv, no input
        [sys.executable, "-c", code],
        cwd=HERE,
        env=os.environ | env,
        check=True,
        stdout=subprocess.PIPE,
        text=True,
    )
    return json.loads(done.stdout.splitlines()[-1])


def _commit():
    """GITHUB_SHA is set by Actions; elsewhere, ask git."""
    sha = os.environ.get("GITHUB_SHA")
    if not sha:
        command = [shutil.which("git"), "rev-parse", "HEAD"]
        sha = subprocess.check_output(command, cwd=HERE, text=True)  # noqa: S603
    return sha[:7]


def processor():
    """The model name that Linux gives; the architecture when there is none."""
    path = Path("/proc/cpuinfo")
    text = path.read_text() if path.exists() else ""
    found = re.search(r"^model name\s*:\s*(.+)$", text, flags=re.M)
    return short_processor(found.group(1)) if found else platform.machine()


def short_processor(name):
    """'AMD EPYC 7763' out of 'AMD EPYC 7763 64-Core Processor'."""
    return re.sub(r"\((?:R|TM)\)| \d+-Core Processor|(?: CPU)? @.*", "", name).strip()


def measure(quick=False):
    """Everything that "publish" needs to know about this machine."""
    return {
        "date": datetime.date.today().isoformat(),
        "commit": _commit(),
        "processor": processor(),
        "pygam_version": metadata.version("pygam"),
        "sides": {
            "pygam": _side("bench_pygam", quick),
            "numpy": _side("bench", quick, ORIGAM_DISABLE_NATIVE="1"),
            "c": _side("bench", quick),
        },
    }


def check(machines):
    """A table compares like with like, or it is not written."""
    for key in ("commit", "pygam_version"):
        if len({machine[key] for machine in machines}) != 1:
            raise ValueError(f"the machines did not measure the same {key}")
    done = {
        tuple((scenario, op) for scenario, ops in results.items() for op in ops)
        for machine in machines
        for results in machine["sides"].values()
    }
    if len(done) != 1:
        raise ValueError("the scenario and operation sets differ between the sides")


def _rows(machines):
    """One row per machine, scenario and operation."""
    for number, machine in enumerate(machines, 1):
        sides = [machine["sides"][side] for side in SIDES]
        for scenario, ops in sides[0].items():
            for op in ops:
                row = [machine["date"], machine["commit"], number]
                row += [machine["processor"], scenario, op]
                row += [side[scenario][op]["time_s"] for side in sides]
                row += [side[scenario][op]["peak_mem_mb"] for side in sides]
                yield dict(zip(COLUMNS, row))


def write_csv(path, machines):
    """Write this run alone: git keeps the former ones."""
    with open(path, "w", newline="") as fh:
        writer = csv.DictWriter(fh, COLUMNS, lineterminator="\n")
        writer.writeheader()
        writer.writerows(_rows(machines))


def _two_digits(value):
    """The runners do not support a third one."""
    return f"{float(f'{value:.2g}'):g}"


def _cell(rows, side, unit):
    """pyGAM divided by origam: the median, and the range when there is one."""
    ratios = [row[f"pygam_{unit}"] / row[f"{side}_{unit}"] for row in rows]
    low, high = _two_digits(min(ratios)), _two_digits(max(ratios))
    # \u2060 forbids a line break inside the range
    spread = "" if low == high else f" ({low}\u2013\u2060{high})"
    return f"{_two_digits(statistics.median(ratios))}\u00d7{spread}"


def scenario_meta(scenario):
    """('Linear', '10k') out of 'linear_8x20_n1e4'."""
    model, _, rest = scenario.partition("_")
    samples = float(rest.rsplit("n", 1)[1])
    return model.capitalize(), f"{samples / 1000:g}k"


def ratio_table(machines, operation):
    """The ratios of one operation as a markdown table, a row per scenario."""
    head = ["Model", "Samples", "origam-NumPy speed-up", "origam-C speed-up"]
    head += ["origam-NumPy memory saving", "origam-C memory saving"]
    lines = [head, ["---"] * len(head)]
    for scenario in machines[0]["sides"]["pygam"]:
        rows = [
            row
            for row in _rows(machines)
            if (row["scenario"], row["op"]) == (scenario, operation)
        ]
        line = [*scenario_meta(scenario)]
        line += [_cell(rows, side, "time_s") for side in ("numpy", "c")]
        line += [_cell(rows, side, "mem_mb") for side in ("numpy", "c")]
        lines.append(line)
    return "\n".join(f"| {' | '.join(line)} |" for line in lines)


def all_tables(machines):
    """One table per operation, each under its title."""
    operations = next(iter(machines[0]["sides"]["pygam"].values()))
    return "\n\n".join(
        f"### {op.replace('_', ' ').capitalize()}\n\n{ratio_table(machines, op)}"
        for op in operations
    )


def _what(machines):
    """What the table shows, when it was measured and where."""
    first = machines[0]
    return (
        f"origam at `{first['commit']}` against pyGAM {first['pygam_version']}, "
        f"measured on {first['date']} on {len(machines)} GitHub runners. Each value "
        "is pyGAM divided by origam: above 1\u00d7, origam is faster, or needs less "
        "memory. It is the median of the runners, with their range in parentheses "
        "when they differ."
    )


def _replace_block(path, name, *paragraphs):
    """Rewrite what stands between two markers, and nothing else."""
    text = path.read_text(encoding="utf-8")
    start, end = f"<!-- {name}:start -->\n", f"\n<!-- {name}:end -->"
    before, rest = text.split(start)
    _, after = rest.split(end)
    block = "\n\n".join(paragraphs)
    path.write_text(before + start + block + end + after, encoding="utf-8")


def publish(files, csv_path, report, homepage):
    machines = [json.loads(Path(file).read_text()) for file in files]
    check(machines)
    write_csv(csv_path, machines)
    names = collections.Counter(machine["processor"] for machine in machines)
    processors = ", ".join(f"{name} ({n})" for name, n in names.most_common())
    tables = all_tables(machines)
    _replace_block(
        report,
        "benchmarks",
        textwrap.fill(_what(machines), 78),
        tables,
        textwrap.fill(f"The processors: {processors}.", 78),
    )
    _replace_block(
        homepage,
        "performance",
        textwrap.fill(_what(machines), 78),
        ratio_table(machines, "fit"),
    )
    return tables


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    commands = parser.add_subparsers(dest="command", required=True)
    one = commands.add_parser("measure")
    one.add_argument("output", type=Path)
    one.add_argument("--quick", action="store_true", help="tiny data, one repeat")
    many = commands.add_parser("publish")
    many.add_argument("files", type=Path, nargs="+")
    args = parser.parse_args()
    if args.command == "measure":
        machine = measure(quick=args.quick)
        args.output.write_text(json.dumps(machine, indent=1))
        print(all_tables([machine]))
    else:
        docs = HERE.parent / "docs"
        readme = HERE.parent / "README.md"
        print(
            publish(args.files, docs / "benchmarks.csv", docs / "benchmarks.md", readme)
        )


if __name__ == "__main__":
    main()
