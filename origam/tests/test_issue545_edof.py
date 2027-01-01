"""Regression tests for the EDoF family of issues (#545, #535, #298, #303)."""

import io
import re
from contextlib import redirect_stdout

import numpy as np

from origam import LinearGAM, s


def _overparameterized_gam():
    rng = np.random.default_rng(0)
    X = rng.uniform(0, 1, 20)[:, None]
    y = X[:, 0] + rng.normal(0, 0.1, 20)
    return LinearGAM(s(0, n_splines=50)).fit(X, y)


def test_overparameterized_edof_per_coef_has_coefficient_length():
    gam = _overparameterized_gam()
    edof_per_coef = gam.statistics_["edof_per_coef"]
    assert len(edof_per_coef) == len(gam.coef_)
    assert np.isfinite(edof_per_coef).all()
    assert np.isclose(edof_per_coef.sum(), gam.statistics_["edof"])


def test_overparameterized_summary_displays_edof():
    gam = _overparameterized_gam()
    buf = io.StringIO()
    with redirect_stdout(buf):
        gam.summary()
    lines = buf.getvalue().splitlines()
    s_rows = [ln for ln in lines if ln.strip().startswith("s(0)")]
    assert s_rows, "summary should contain a row for the spline term"
    # EDoF is the 4th column: its cell lies under the 4th run of the rule
    rule = next(ln for ln in lines if re.fullmatch("(=+ ){5}=+", ln))
    start, end = [run.span() for run in re.finditer("=+", rule)][3]
    edof_field = s_rows[0][start:end].strip()
    assert edof_field, "EDoF cell must not be empty for overparameterized fits"
    assert float(edof_field) >= 0.0
