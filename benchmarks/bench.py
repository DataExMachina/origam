"""Benchmark harness for pyGAM performance work (M3-00, #99, #471).

Measures wall time (best of N repeats) and peak allocated memory
(tracemalloc, single pass) for representative fit / gridsearch /
confidence_intervals workloads. Every M3 optimization task verifies
against the numbers recorded in docs/benchmarks-baseline.md.

Run:  uv run --no-sync python benchmarks/bench.py [--json out.json]
"""

import argparse
import json
import time
import tracemalloc

import numpy as np

from origam import LinearGAM, s

N_SPLINES = 20
N_FEATURES = 8

SCENARIOS = {
    "linear_8x20_n1e4": {"n": 10_000},
    "linear_8x20_n1e5": {"n": 100_000},
}
OPS = ("fit", "gridsearch", "confidence_intervals")


def make_data(n, seed=0):
    rng = np.random.default_rng(seed)
    X = rng.uniform(0, 1, (n, N_FEATURES))
    y = np.sin(2 * np.pi * X).sum(axis=1) + rng.normal(0, 0.1, n)
    return X, y


def make_model():
    terms = s(0, n_splines=N_SPLINES)
    for i in range(1, N_FEATURES):
        terms = terms + s(i, n_splines=N_SPLINES)
    return LinearGAM(terms)


def _measure(op, repeats, **kwargs):
    """Best-of-repeats wall time, plus peak allocated memory on one pass."""

    def once():
        if op == "fit":
            make_model().fit(kwargs["X"], kwargs["y"])
        elif op == "gridsearch":
            make_model().gridsearch(
                kwargs["X"], kwargs["y"], lam=kwargs["lam"], progress=False
            )
        elif op == "confidence_intervals":
            kwargs["gam"].confidence_intervals(kwargs["X"], width=0.95)

    best = float("inf")
    for _ in range(repeats):
        start = time.perf_counter()
        once()
        best = min(best, time.perf_counter() - start)

    tracemalloc.start()
    once()
    _, peak = tracemalloc.get_traced_memory()
    tracemalloc.stop()
    return {"time_s": best, "peak_mem_mb": peak / 1e6}


def run(quick=False, repeats=None):
    if quick:
        scenarios = {name: {"n": 600} for name in SCENARIOS}
        repeats = 1
        lam_grid = np.logspace(-1, 1, 2)
    else:
        scenarios = SCENARIOS
        repeats = repeats or 3
        lam_grid = np.logspace(-3, 3, 7)

    results = {}
    for name, cfg in scenarios.items():
        X, y = make_data(cfg["n"])
        fitted = make_model().fit(X, y)
        results[name] = {
            "fit": _measure("fit", repeats, X=X, y=y),
            "gridsearch": _measure("gridsearch", repeats, X=X, y=y, lam=lam_grid),
            "confidence_intervals": _measure(
                "confidence_intervals", repeats, X=X, gam=fitted
            ),
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--json", type=str, default=None, help="write results as json")
    args = parser.parse_args()

    results = run()
    header = f"{'scenario':<22}{'operation':<26}{'time_s':>10}{'peak_mem_mb':>14}"
    print(header)
    print("-" * len(header))
    for scenario, ops in results.items():
        for op, measurement in ops.items():
            print(
                f"{scenario:<22}{op:<26}{measurement['time_s']:>10.3f}"
                f"{measurement['peak_mem_mb']:>14.1f}"
            )
    if args.json:
        with open(args.json, "w") as fh:
            json.dump(results, fh, indent=2)


if __name__ == "__main__":
    main()
