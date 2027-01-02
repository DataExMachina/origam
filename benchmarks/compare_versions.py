"""Time two versions of origam on one machine, in turns.

    python benchmarks/compare_versions.py ../before/.venv/bin/python .venv/bin/python

Each argument is a Python where one version is installed. Both run the same
benchmarks/bench.py, five times each, and the best time of each side counts: a
machine slows down and speeds up, and in turns it does so for both. When an
operation looks slower, five more turns decide.

The exit code is 1 when an operation takes 25% more time or 10% more memory.
The workflow speed.yml runs this on every pull request that changes the code.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from compare_pygam import processor, scenario_meta

BENCH = Path(__file__).resolve().parent / "bench.py"
TURNS = 5
LIMITS = {"time": 1.25, "memory": 1.10}


def one_pass(python, quick=False):
    """{(scenario, operation): (seconds, megabytes)} for one version."""
    with tempfile.TemporaryDirectory() as folder:
        out = Path(folder) / "pass.json"
        # not resolve(): it would follow the link out of the environment
        command = [os.path.abspath(python), str(BENCH), "--json", str(out)]
        command += ["--quick"] if quick else []
        subprocess.run(  # noqa: S603 - fixed argv, no input
            command, check=True, stdout=subprocess.DEVNULL
        )
        results = json.loads(out.read_text())
    return {
        (scenario, op): (measured["time_s"], measured["peak_mem_mb"])
        for scenario, ops in results.items()
        for op, measured in ops.items()
    }


def take_turns(before, after, turns, quick=False):
    """The passes of each version, which goes first one turn out of two."""
    passes = [], []
    for turn in range(turns):
        sides = [(before, passes[0]), (after, passes[1])]
        for python, side in sides if turn % 2 == 0 else reversed(sides):
            side.append(one_pass(python, quick))
    return passes


def _best(passes, key):
    """The best time and the best memory over the passes."""
    return [min(one[key][i] for one in passes) for i in (0, 1)]


def _name(scenario, op):
    return op.replace("_", " ").capitalize(), *scenario_meta(scenario)


def worse(before, after):
    """One sentence per operation that crosses a limit."""
    found = []
    for key in before[0]:
        op, model, samples = _name(*key)
        pairs = zip(LIMITS.items(), _best(before, key), _best(after, key))
        for (what, limit), old, new in pairs:
            if new > limit * old:
                found.append(
                    f"{op}, {model} {samples}: {new / old - 1:.0%} more {what}"
                )
    return found


def _milliseconds(seconds):
    """Three digits: '1.35 ms', '109 ms', '1030 ms'."""
    return f"{float(f'{1000 * seconds:.3g}'):g} ms"


def _change(old, new):
    """'+3%' or '\u22123%': GitHub shows the minus sign as wide as the plus."""
    return f"{new / old - 1:+.0%}".replace("-", "\u2212").replace("\u22120%", "+0%")


def table(before, after):
    lines = [
        "| Operation | Model | Samples | Before | After | Time | Memory |",
        "|---|---|---|---|---|---|---|",
    ]
    for key in before[0]:
        (t0, m0), (t1, m1) = _best(before, key), _best(after, key)
        cells = [*_name(*key), _milliseconds(t0), _milliseconds(t1)]
        cells += [_change(t0, t1), _change(m0, m1)]
        lines.append(f"| {' | '.join(cells)} |")
    return "\n".join(lines)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("before", help="a Python with the reference version")
    parser.add_argument("after", help="a Python with the version to check")
    parser.add_argument("--quick", action="store_true", help="tiny data, to try it")
    args = parser.parse_args(argv)

    before, after = take_turns(args.before, args.after, TURNS, args.quick)
    if worse(before, after):
        more = take_turns(args.before, args.after, TURNS, args.quick)
        before, after = before + more[0], after + more[1]
    found = worse(before, after)
    report = [
        "### Speed, before and after",
        "\n".join(f"- **{sentence}**" for sentence in found)
        or "No operation takes 25% more time or 10% more memory.",
        table(before, after),
        f"Best of {len(before)} turns on {processor()}. Two runs of the same code "
        "differ by a few percent, up to ten on the shortest operations.",
    ]
    report = "\n\n".join(report) + "\n"
    print(report)
    if "GITHUB_STEP_SUMMARY" in os.environ:
        with open(os.environ["GITHUB_STEP_SUMMARY"], "a", encoding="utf-8") as fh:
            fh.write(report)
    return int(bool(found))


if __name__ == "__main__":
    sys.exit(main())
