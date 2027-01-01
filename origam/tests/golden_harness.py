"""Golden-output harness (M4): record and verify frozen model outputs.

Freezes the current dense-path outputs across families x links x
weights x exposure x constraints, on fixed seeds, as one npz archive
per scenario plus a manifest. Drift detection delegates to
:data:`origam.tests.golden.compare.compare_golden` (every drift
reported at once), so the M5 solver swap can be verified with a full
diff instead of a first failure.

Usage::

    uv run --no-sync python -m origam.tests.golden_harness record
    uv run --no-sync python -m origam.tests.golden_harness verify

The committed archives under ``origam/tests/golden/archives/`` are
verified by ``origam/tests/test_golden_outputs.py`` on every suite run.
Archives are not byte-hashed: npz zip metadata is not reproducible,
and verification is tolerance-based by design.
"""

import argparse
import datetime
import json
import platform
import subprocess
import time
import zipfile
import zlib
from pathlib import Path

import numpy as np
import scipy

import origam
from origam import (
    GAM,
    GammaGAM,
    InvGaussGAM,
    LinearGAM,
    LogisticGAM,
    PoissonGAM,
    f,
    l,
    s,
    te,
)
from origam.tests.golden.compare import GoldenDriftError, compare_golden

GOLDEN_DIR = Path(__file__).resolve().parent / "golden"
ARCHIVE_DIR = GOLDEN_DIR / "archives"
MANIFEST_PATH = ARCHIVE_DIR / "manifest.json"
SEED_BASE = 1000
N_SAMPLES = 600
N_GRID = 50
DEFAULT_RTOR = 1e-8
# the manifest is repo-tracked content: an absurd rtol must fail loudly
# instead of silently disarming verification for a scenario. Raised from
# 1e-4 during the M5-W5 calibration: the measured constraint-endpoint
# coef drift (linear_monotonic_inc, 2.05e-4) is real physics - the
# constraint pseudo-penalty is rebuilt from coef_ each PIRLS iteration,
# so eps-wide activation boundaries make the endpoint tolerance-limited.
# 1e-3 still disarms absurd values while accommodating that measured
# bound with headroom.
MAX_RTOR = 1e-3

# calibrated per-family tolerance policy (post-M5-F1): the statistics
# (se/ci/cov/edof) always route through the legacy QR square-root route
# and reproduce the legacy archives to ~1e-14, so their tiers pin
# cross-machine noise only; coef_/predictions carry the PIRLS
# convergence-floor endpoint drift of the re-factored solve (measured
# maxima across the 17 scenarios, headroom ~2-10x):
#   coef_  normal 2.0e-6 (linear_weights), glm 5.7e-5 (poisson_mixed)
#   predictions 4.9e-7 and ci 4.5e-7 on linear_monotonic_inc only
#   (constraint-activation endpoint - override below); se 2.5e-8,
#   edof_per_coef 1.9e-12 (Accelerate); scalars 3.5e-10.
# Cross-BLAS (OpenBLAS/MKL on linux+windows CI) plus the runner-host
# lottery (GitHub rotates hosts; OpenBLAS dispatches CPU-specific
# kernels): two keys needed overrides. edof_per_coef on
# linear_monotonic_inc measured 1.7e-11 on one host and 3.6e-9 on
# others - above the Accelerate-calibrated 1e-11/1e-10 - so the
# endpoint is pinned at 1e-8. se drifts 1.096e-7 on the same scenario
# (the constraint-activation endpoint that already carries
# predictions/ci overrides) - pinned at 1e-6. The committed manifest
# carries the verifying tolerances; the reconciliation test pins it to
# this policy.
_TOLERANCE_POLICY = [
    (
        ("coef_",),
        {"normal": 1e-5, "glm": 1e-4},
    ),
    (
        ("predictions",),
        {"normal": 1e-10, "glm": 1e-10},
    ),
    (
        ("edof",),
        {"normal": 1e-10, "glm": 1e-10},
    ),
    (
        ("edof_per_coef",),
        {"normal": 1e-10, "glm": 1e-10},
    ),
    (
        ("scale", "AIC", "AICc", "loglikelihood", "deviance", "gcv_ubre"),
        {"normal": 1e-9, "glm": 1e-9},
    ),
    (
        ("se", "ci"),
        {"normal": 1e-7, "glm": 1e-7, "inv_gauss": 1e-7},
    ),
]

# per-scenario overrides on top of the family tiers (measured): the
# constraint-activation endpoint of linear_monotonic_inc moves coef_,
# predictions, ci, se and edof_per_coef at the PIRLS tolerance scale
# while every other scenario stays at the solver-noise floor
_SCENARIO_TOLERANCE_OVERRIDES = {
    "linear_monotonic_inc": {
        "coef_": 1e-3,
        "predictions": 1e-6,
        "ci": 1e-6,
        "se": 1e-6,
        "edof_per_coef": 1e-8,
    },
    # the posterior covariance amplifies the tail directions more than
    # the sandwich did: the C-vs-NumPy se drift of the constraint
    # endpoint moved from the solver-noise floor (1e-7) to a measured
    # 2.9e-7 (every other scenario stays at the floor)
    "poisson_monotonic_dec": {
        "se": 1e-6,
    },
}


def _tolerance_for(family, link, name=None):
    is_glm = not (family == "normal" and link == "identity")
    per_key = {}
    for keys, tolerances in _TOLERANCE_POLICY:
        if family == "inv_gauss" and "inv_gauss" in tolerances:
            tol = tolerances["inv_gauss"]
        elif is_glm:
            tol = tolerances["glm"]
        else:
            tol = tolerances["normal"]
        for key in keys:
            per_key[key] = tol
    for key, value in _SCENARIO_TOLERANCE_OVERRIDES.get(name, {}).items():
        per_key[key] = value
    return {
        "kind": "global_relative_max_abs",
        "rtol": DEFAULT_RTOR,
        "per_key_rtol": per_key,
    }


OUTPUT_KEYS = frozenset(
    {
        "coef_",
        "edof",
        "scale",
        "AIC",
        "AICc",
        "loglikelihood",
        "deviance",
        "gcv_ubre",
        "edof_per_coef",
        "se",
        "predictions",
        "ci",
    }
)


def _y_linear(rng, X):
    return np.sin(4 * X).sum(axis=1) + rng.normal(0, 0.1, len(X))


def _y_linear_positive(rng, X):
    return np.clip(_y_linear(rng, X), 0.01, None)


def _y_positive(rng, X):
    return np.exp(0.5 + 0.5 * np.sin(4 * X).sum(axis=1)) + 0.5


def _y_binary(rng, X):
    p = 1 / (1 + np.exp(-(4 * X[:, 0] - 2)))
    return (rng.uniform(0, 1, len(X)) < p).astype(int)


def _y_counts(rng, X):
    return rng.poisson(np.exp(0.3 + X.sum(axis=1)))


def _x_default(rng):
    # MUST stay identical to the pre-x_fn draw so existing archives
    # verify without re-recording (the seed stream shifts otherwise)
    return rng.uniform(0.05, 1, (N_SAMPLES, 2))


def _x_with_factor(n_cont, n_cat=4):
    """Continuous columns followed by one trailing categorical column."""

    def build(rng):
        cont = rng.uniform(0.05, 1, (N_SAMPLES, n_cont))
        cat = rng.integers(0, n_cat, (N_SAMPLES, 1)).astype(float)
        return np.hstack([cont, cat])

    return build


def _scenario(
    name, family, link, factory, y_fn, weights=False, exposure=False, x_fn=_x_default
):
    return {
        "name": name,
        "family": family,
        "link": link,
        "factory": factory,
        "y_fn": y_fn,
        "weights": weights,
        "exposure": exposure,
        "constraints": None,
        "x_fn": x_fn,
        "tolerance": _tolerance_for(family, link, name=name),
    }


def _scenario_constrained(name, family, link, factory, y_fn, constraints):
    scenario = _scenario(name, family, link, factory, y_fn)
    scenario["constraints"] = constraints
    return scenario


SCENARIOS = [
    _scenario(
        "linear_identity",
        "normal",
        "identity",
        lambda: LinearGAM(s(0) + s(1)),
        _y_linear,
    ),
    _scenario(
        "normal_log_link",
        "normal",
        "log",
        lambda: GAM(s(0) + s(1), distribution="normal", link="log"),
        _y_linear_positive,
    ),
    _scenario(
        "logistic_logit",
        "binomial",
        "logit",
        lambda: LogisticGAM(s(0) + s(1)),
        _y_binary,
    ),
    _scenario(
        "poisson_log",
        "poisson",
        "log",
        lambda: PoissonGAM(s(0) + s(1)),
        _y_counts,
    ),
    _scenario(
        "poisson_log_exposure",
        "poisson",
        "log",
        lambda: PoissonGAM(s(0) + s(1)),
        _y_counts,
        exposure=True,
    ),
    _scenario(
        "poisson_identity",
        "poisson",
        "identity",
        lambda: GAM(s(0) + s(1), distribution="poisson", link="identity"),
        _y_counts,
    ),
    _scenario(
        "gamma_inverse",
        "gamma",
        "inverse",
        lambda: GammaGAM(s(0) + s(1)),
        _y_positive,
    ),
    _scenario(
        "gamma_log_link",
        "gamma",
        "log",
        lambda: GAM(s(0) + s(1), distribution="gamma", link="log"),
        _y_positive,
    ),
    _scenario(
        "invgauss_inverse",
        "inv_gauss",
        "inverse",
        lambda: InvGaussGAM(s(0) + s(1)),
        _y_positive,
    ),
    _scenario(
        "linear_weights",
        "normal",
        "identity",
        lambda: LinearGAM(s(0) + s(1)),
        _y_linear,
        weights=True,
    ),
    _scenario(
        "logistic_weights",
        "binomial",
        "logit",
        lambda: LogisticGAM(s(0) + s(1)),
        _y_binary,
        weights=True,
    ),
    _scenario_constrained(
        "linear_monotonic_inc",
        "normal",
        "identity",
        lambda: LinearGAM(s(0, constraints="monotonic_inc") + s(1)),
        _y_linear,
        "monotonic_inc",
    ),
    _scenario_constrained(
        "poisson_monotonic_dec",
        "poisson",
        "log",
        lambda: PoissonGAM(s(0, constraints="monotonic_dec") + s(1)),
        _y_counts,
        "monotonic_dec",
    ),
    # term-structure coverage for the M5 sparse-core swap (M4 recap §4b):
    # tensor products, factor terms, and a mixed spline/linear/factor model
    _scenario(
        "linear_tensor",
        "normal",
        "identity",
        lambda: LinearGAM(te(0, 1, n_splines=[8, 8])),
        _y_linear,
    ),
    _scenario(
        "linear_factor",
        "normal",
        "identity",
        lambda: LinearGAM(s(0) + f(1)),
        _y_linear,
        x_fn=_x_with_factor(n_cont=1),
    ),
    _scenario(
        "poisson_mixed",
        "poisson",
        "log",
        # the archive was recorded with a ridge of 0.6 on the raw slope of l(1).
        # On the slope per standard deviation, that is 0.6 over its variance
        lambda: PoissonGAM(s(0) + l(1, lam=0.6 / 0.08586739248418833) + f(2)),
        _y_counts,
        x_fn=_x_with_factor(n_cont=2, n_cat=3),
    ),
    _scenario(
        "logistic_tensor",
        "binomial",
        "logit",
        lambda: LogisticGAM(te(0, 1, n_splines=[8, 8])),
        _y_binary,
    ),
]


def _seed_for(scenario):
    """Deterministic per-scenario seed, stable under matrix insertion
    (positional seeds would reseed every later scenario when one is
    added mid-matrix)."""
    return SEED_BASE + zlib.crc32(scenario["name"].encode("utf-8"))


def _fit_scenario(scenario, index=None):
    """Build the seeded data, fit, and return (gam, X_grid, fit_seconds)."""
    rng = np.random.default_rng(_seed_for(scenario))
    X = scenario["x_fn"](rng)
    y = scenario["y_fn"](rng, X)

    kwargs = {}
    if scenario["weights"]:
        kwargs["weights"] = rng.uniform(0.5, 2.0, len(X))
    if scenario["exposure"]:
        kwargs["exposure"] = rng.uniform(0.5, 2.0, len(X))

    start = time.perf_counter()
    gam = scenario["factory"]().fit(X, y, **kwargs)
    fit_seconds = time.perf_counter() - start
    return gam, X[:N_GRID], fit_seconds


def _capture(gam, X_grid):
    """The frozen output set for one scenario (all plain arrays)."""
    stats = gam.statistics_
    score = stats["GCV"] if stats.get("GCV") is not None else stats.get("UBRE")
    return {
        "coef_": np.asarray(gam.coef_, dtype=float),
        "edof": np.asarray(stats["edof"], dtype=float),
        "scale": np.asarray(stats["scale"], dtype=float),
        "AIC": np.asarray(stats["AIC"], dtype=float),
        "AICc": np.asarray(stats["AICc"], dtype=float),
        "loglikelihood": np.asarray(stats["loglikelihood"], dtype=float),
        "deviance": np.asarray(stats["deviance"], dtype=float),
        "gcv_ubre": np.asarray(score, dtype=float),
        "edof_per_coef": np.asarray(stats["edof_per_coef"], dtype=float),
        "se": np.asarray(stats["se"], dtype=float),
        "predictions": np.asarray(gam.predict(X_grid), dtype=float),
        "ci": np.asarray(gam.confidence_intervals(X_grid, width=0.9), dtype=float),
    }


def _git_sha():
    try:
        out = subprocess.run(  # noqa: S603 - fixed argv, no untrusted input
            ["git", "rev-parse", "HEAD"],
            capture_output=True,
            text=True,
            timeout=10,
            check=True,
        )
        return out.stdout.strip()
    except Exception:
        return None


def record(out_dir=ARCHIVE_DIR, manifest_path=None):
    """Fit every scenario on fixed seeds and freeze the outputs.

    Both the archives and the manifest are written under ``out_dir``:
    the manifest lands at ``out_dir / manifest.json`` unless an explicit
    ``manifest_path`` is given, so a redirected record() can never touch
    the committed manifest.
    """
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if manifest_path is None:
        manifest_path = out_dir / "manifest.json"

    scenario_meta = []
    for scenario in SCENARIOS:
        gam, X_grid, fit_seconds = _fit_scenario(scenario)
        outputs = _capture(gam, X_grid)
        np.savez(out_dir / f"{scenario['name']}.npz", **outputs)
        scenario_meta.append(
            {
                "name": scenario["name"],
                "family": scenario["family"],
                "link": scenario["link"],
                "weights": scenario["weights"],
                "exposure": scenario["exposure"],
                "constraints": scenario["constraints"],
                "seed": _seed_for(scenario),
                "outputs": {k: list(v.shape) for k, v in outputs.items()},
                "tolerance": scenario["tolerance"],
                "fit_seconds": round(fit_seconds, 4),
            }
        )

    manifest = {
        "created": datetime.datetime.now(datetime.UTC).isoformat(),
        "git_sha": _git_sha(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "origam_version": getattr(origam, "__version__", None),
        "seed_base": SEED_BASE,
        "n_samples": N_SAMPLES,
        "note": (
            "archives are tolerance-verified, not byte-hashed: npz zip "
            "metadata is not byte-reproducible"
        ),
        "scenarios": scenario_meta,
    }
    manifest_path = Path(manifest_path)
    manifest_path.write_text(json.dumps(manifest, indent=2))
    return {"recorded": len(SCENARIOS), "manifest": manifest_path}


def load_manifest(path=MANIFEST_PATH):
    return json.loads(Path(path).read_text())


def verify(archive_dir=ARCHIVE_DIR, manifest_path=MANIFEST_PATH):
    """Re-fit every manifest scenario and compare against the archives.

    Returns ``{"ok": bool, "mismatches": [...], "missing": [...],
    "orphans": [...], "unfrozen": [...]}`` - ok is True only when every
    manifest scenario verifies, every harness scenario is frozen, and
    there are no missing or orphaned archives.
    """
    archive_dir = Path(archive_dir)
    manifest = load_manifest(manifest_path)
    by_name = {s["name"]: s for s in SCENARIOS}

    mismatches = []
    missing = []
    for meta in manifest["scenarios"]:
        name = meta["name"]
        archive = archive_dir / f"{name}.npz"
        if not archive.exists():
            missing.append(name)
            continue
        if name not in by_name:
            mismatches.append(
                {
                    "scenario": name,
                    "detail": "scenario exists in manifest but not in the "
                    "current harness definition",
                }
            )
            continue
        tolerance = meta.get("tolerance", {})
        if tolerance.get("kind") != "global_relative_max_abs":
            mismatches.append(
                {
                    "scenario": name,
                    "detail": f"unknown tolerance kind "
                    f"{tolerance.get('kind')!r} - refusing to verify",
                }
            )
            continue
        try:
            rtol = float(tolerance.get("rtol", DEFAULT_RTOR))
            per_key_rtol = {
                k: float(v) for k, v in tolerance.get("per_key_rtol", {}).items()
            }
        except (TypeError, ValueError, OverflowError) as error:
            mismatches.append(
                {
                    "scenario": name,
                    "detail": f"malformed tolerance in manifest: {error}",
                }
            )
            continue
        labeled = {
            "rtol(global)": rtol,
            **{f"rtol({k})": v for k, v in per_key_rtol.items()},
        }
        out_of_range = {k: v for k, v in labeled.items() if not 0 < v <= MAX_RTOR}
        if out_of_range:
            mismatches.append(
                {
                    "scenario": name,
                    "detail": f"manifest rtol values outside "
                    f"(0, {MAX_RTOR}] - refusing to verify: {out_of_range}",
                }
            )
            continue
        try:
            with np.load(archive, allow_pickle=False) as data:
                expected = {k: data[k] for k in data.files}
        except (ValueError, OSError, zipfile.BadZipFile) as error:
            # object-dtype archives fail closed here (allow_pickle=False);
            # truncated archives raise BadZipFile, not ValueError
            mismatches.append(
                {"scenario": name, "detail": f"archive unreadable: {error}"}
            )
            continue
        gam, X_grid, _ = _fit_scenario(by_name[name])
        observed = _capture(gam, X_grid)
        try:
            compare_golden(
                observed,
                expected,
                rtol=rtol,
                per_key_rtol=per_key_rtol,
            )
        except GoldenDriftError as error:
            mismatches.append({"scenario": name, "detail": str(error)})

    archived_names = {p.stem for p in archive_dir.glob("*.npz")}
    manifest_names = {s["name"] for s in manifest["scenarios"]}
    orphans = sorted(archived_names - manifest_names)
    # a scenario defined in code but absent from manifest+archives must
    # fail verification too - otherwise new scenarios silently escape
    # the golden net
    unfrozen = sorted(set(by_name) - manifest_names)

    return {
        "ok": not (mismatches or missing or orphans or unfrozen),
        "mismatches": mismatches,
        "missing": missing,
        "orphans": orphans,
        "unfrozen": unfrozen,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["record", "verify"])
    args = parser.parse_args()

    if args.action == "record":
        result = record()
        print(f"recorded {result['recorded']} scenarios -> {result['manifest']}")
    else:
        result = verify()
        for mismatch in result["mismatches"]:
            print(f"DRIFT [{mismatch['scenario']}]\n{mismatch['detail']}")
        for name in result["missing"]:
            print(f"MISSING archive: {name}")
        for name in result["orphans"]:
            print(f"ORPHAN archive: {name}")
        for name in result["unfrozen"]:
            print(f"UNFROZEN scenario: {name}")
        print("OK" if result["ok"] else "FAILED")
        raise SystemExit(0 if result["ok"] else 1)


if __name__ == "__main__":
    main()
