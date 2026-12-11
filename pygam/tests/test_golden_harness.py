"""Golden-output harness contract tests (M4).

The harness freezes model outputs across families x links x weights x
exposure x constraints (fixed seeds, npz + manifest). These tests pin
its structure and its record/verify round-trip on a temporary
directory; the committed goldens themselves are verified by
test_golden_outputs.py.
"""

import numpy as np
import pytest

from pygam.tests import golden_harness as gh


def test_scenario_matrix_covers_the_required_axes():
    families = {s["family"] for s in gh.SCENARIOS}
    assert families == {"normal", "binomial", "poisson", "gamma", "inv_gauss"}
    assert any(s["link"] not in ("identity", "logit") for s in gh.SCENARIOS), (
        "at least one non-default link"
    )
    assert any(s["weights"] for s in gh.SCENARIOS)
    assert any(s["exposure"] for s in gh.SCENARIOS)
    assert any(s["constraints"] for s in gh.SCENARIOS)
    names = [s["name"] for s in gh.SCENARIOS]
    assert len(names) == len(set(names))


def test_record_then_verify_roundtrip(tmp_path):
    result = gh.record(out_dir=tmp_path)
    assert result["recorded"] == len(gh.SCENARIOS)

    ok = gh.verify(golden_dir=tmp_path)
    assert ok["ok"], ok["mismatches"]
    assert ok["missing"] == []
    assert ok["orphans"] == []


def test_verify_detects_tampered_values(tmp_path):
    gh.record(out_dir=tmp_path)
    name = gh.SCENARIOS[0]["name"]
    path = tmp_path / f"{name}.npz"
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    key = "coef_"
    arrays[key] = arrays[key] + 1e-3
    np.savez(path, **arrays)

    ok = gh.verify(golden_dir=tmp_path)
    assert not ok["ok"]
    assert any(
        m["scenario"] == name and key in m["detail"] for m in ok["mismatches"]
    )


def test_verify_detects_missing_and_orphan_archives(tmp_path):
    gh.record(out_dir=tmp_path)
    # orphan: an archive no scenario claims
    np.savez(tmp_path / "orphan_scenario.npz", coef_=np.zeros(3))
    # missing: remove one recorded archive
    (tmp_path / f"{gh.SCENARIOS[0]['name']}.npz").unlink()

    ok = gh.verify(golden_dir=tmp_path)
    assert not ok["ok"]
    assert gh.SCENARIOS[0]["name"] in ok["missing"]
    assert "orphan_scenario" in ok["orphans"]


def test_verify_matches_recorded_tolerance_contract(tmp_path):
    """A perturbation within the recorded tolerance must still verify."""
    gh.record(out_dir=tmp_path)
    name = gh.SCENARIOS[0]["name"]
    path = tmp_path / f"{name}.npz"
    with np.load(path) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["coef_"] = arrays["coef_"] * (1 + 1e-12)
    np.savez(path, **arrays)
    ok = gh.verify(golden_dir=tmp_path)
    assert ok["ok"], ok["mismatches"]
