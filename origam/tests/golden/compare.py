"""Golden-output comparison for the M4 harness.

Compares freshly fitted outputs against frozen golden values and
reports EVERY drift at once (M5 development needs the full diff, not
the first failure).
"""

import numpy as np


class GoldenDriftError(AssertionError):
    """Raised when observed outputs drift beyond the golden tolerances."""


def _relative_diff(observed, expected):
    scale = max(float(np.max(np.abs(expected))), 1e-300)
    return float(np.max(np.abs(observed - expected))) / scale


def compare_golden(observed, expected, rtol=1e-8, per_key_rtol=None, path=""):
    """Compare observed against expected, elementwise, with a global
    relative tolerance.

    Parameters
    ----------
    observed, expected : dict of arrays
    rtol : float
        global relative tolerance (denominator: max |expected|)
    per_key_rtol : dict, optional
        per-key tolerance overrides (e.g. a looser bound for cov)
    path : str
        key prefix for nested calls

    Raises
    ------
    GoldenDriftError
        listing every mismatched key, its max absolute and relative
        difference, and the tolerance that was violated. Also raised
        for missing/unexpected keys, shape mismatches, and NaN/inf.
    """
    per_key_rtol = per_key_rtol or {}
    drifts = []

    missing = sorted(set(expected) - set(observed))
    unexpected = sorted(set(observed) - set(expected))
    for key in missing:
        drifts.append(f"{path}{key}: MISSING from observed outputs")
    for key in unexpected:
        drifts.append(f"{path}{key}: UNEXPECTED in observed outputs")

    for key in sorted(set(expected) & set(observed)):
        obs, exp = observed[key], expected[key]
        exp_arr = np.asarray(exp)
        obs_arr = np.asarray(obs)
        key_path = f"{path}{key}"
        if exp_arr.shape != obs_arr.shape:
            drifts.append(
                f"{key_path}: shape {obs_arr.shape} != golden {exp_arr.shape}"
            )
            continue
        if not np.isfinite(exp_arr).all():
            bad = np.argwhere(~np.isfinite(exp_arr))
            drifts.append(
                f"{key_path}: NaN/inf in golden values at indices {bad.tolist()[:5]}"
            )
            continue
        if not np.isfinite(obs_arr).all():
            bad = np.argwhere(~np.isfinite(obs_arr))
            drifts.append(
                f"{key_path}: NaN/inf in observed outputs at indices {bad.tolist()[:5]}"
            )
            continue
        tol = per_key_rtol.get(key, rtol)
        rel = _relative_diff(obs_arr, exp_arr)
        if rel > tol:
            abs_diff = float(np.max(np.abs(obs_arr - exp_arr)))
            drifts.append(
                f"{key_path}: max_abs_diff={abs_diff:.3e}, "
                f"max_rel_diff={rel:.3e} > tolerance {tol:.3e}"
            )

    if drifts:
        raise GoldenDriftError(
            "golden outputs drifted beyond tolerance:\n  " + "\n  ".join(drifts)
        )
