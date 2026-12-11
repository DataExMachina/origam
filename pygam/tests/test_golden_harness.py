"""Golden-output harness contract tests (M4).

The harness freezes model outputs across families x links x weights x
exposure x constraints (fixed seeds, npz + manifest). These tests pin
its structure and its record/verify round-trip on a temporary
directory; the committed goldens themselves are verified by
test_golden_outputs.py.
"""

import numpy as np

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
    # term structures the M5 sparse core must protect (the M4 matrix was
    # all two-univariate-spline scenarios)
    assert any("tensor" in n for n in names), "no tensor-product scenario"
    assert any("factor" in n for n in names), "no factor-term scenario"
    assert any("mixed" in n for n in names), "no mixed-term scenario"
    # seeds derive from names: inserting a scenario must not reseed others
    seeds = [gh._seed_for(s) for s in gh.SCENARIOS]
    assert len(set(seeds)) == len(seeds)


def test_tolerance_policy_staged_per_family():
    """The M5-W5 calibrated policy: per-key overrides on every scenario.
    Tiers are the measured sparse-core vs legacy-QR+SVD drift bounds
    (see _TOLERANCE_POLICY comments); inv_gauss keeps the loosest
    variance tier."""
    for scenario in gh.SCENARIOS:
        tolerance = scenario["tolerance"]
        assert tolerance["kind"] == "global_relative_max_abs"
        per_key = tolerance["per_key_rtol"]
        assert set(per_key) == {
            "coef_",
            "predictions",
            "edof",
            "edof_per_coef",
            "scale",
            "AIC",
            "AICc",
            "loglikelihood",
            "deviance",
            "gcv_ubre",
            "se",
            "ci",
        }
        is_glm = not (scenario["family"] == "normal" and scenario["link"] == "identity")
        first_order = 1e-7 if is_glm else 1e-8
        overrides = gh._SCENARIO_TOLERANCE_OVERRIDES.get(scenario["name"], {})
        assert per_key["coef_"] == overrides.get(
            "coef_", 1e-4 if is_glm else 1e-6
        ), (scenario["name"], "coef_")
        assert per_key["predictions"] == overrides.get(
            "predictions", 1e-6
        ), (scenario["name"], "predictions")
        assert per_key["edof"] == first_order, (scenario["name"], "edof")
        assert per_key["edof_per_coef"] == overrides.get(
            "edof_per_coef", 1e-5 if not is_glm else 1e-6
        ), (scenario["name"], "edof_per_coef")
        for key in ("scale", "AIC", "AICc", "loglikelihood", "deviance", "gcv_ubre"):
            assert per_key[key] == first_order, (scenario["name"], key)
        assert per_key["se"] == overrides.get("se", 1e-4), (scenario["name"], "se")
        assert per_key["ci"] == 1e-4, (scenario["name"], "ci")


def test_record_then_verify_roundtrip(tmp_path):
    result = gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert result["recorded"] == len(gh.SCENARIOS)

    ok = gh.verify(
        archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json"
    )
    assert ok["ok"], ok["mismatches"]
    assert ok["missing"] == []
    assert ok["orphans"] == []
    assert ok["unfrozen"] == []


def test_verify_detects_tampered_values(tmp_path):
    gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    name = gh.SCENARIOS[0]["name"]
    path = tmp_path / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    key = "coef_"
    arrays[key] = arrays[key] + 1e-3
    np.savez(path, **arrays)

    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert not ok["ok"]
    assert any(
        m["scenario"] == name and key in m["detail"] for m in ok["mismatches"]
    )


def test_verify_detects_missing_and_orphan_archives(tmp_path):
    gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    # orphan: an archive no scenario claims
    np.savez(tmp_path / "orphan_scenario.npz", coef_=np.zeros(3))
    # missing: remove one recorded archive
    (tmp_path / f"{gh.SCENARIOS[0]['name']}.npz").unlink()

    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert not ok["ok"]
    assert gh.SCENARIOS[0]["name"] in ok["missing"]
    assert "orphan_scenario" in ok["orphans"]


def test_verify_detects_unfrozen_scenarios(tmp_path):
    """A scenario defined in code but absent from the manifest must fail
    verification (review round 1: the CLI failed open on it)."""
    gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    trimmed = gh.load_manifest(tmp_path / "manifest.json")
    trimmed["scenarios"] = trimmed["scenarios"][:-1]
    (tmp_path / "manifest.json").write_text(
        __import__("json").dumps(trimmed)
    )
    (tmp_path / f"{gh.SCENARIOS[-1]['name']}.npz").unlink()

    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert not ok["ok"]
    assert gh.SCENARIOS[-1]["name"] in ok["unfrozen"]


def test_verify_rejects_absurd_manifest_tolerance(tmp_path):
    gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    name = gh.SCENARIOS[0]["name"]
    path = tmp_path / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["coef_"] = arrays["coef_"] + 1.0  # massive drift
    np.savez(path, **arrays)

    manifest = gh.load_manifest(tmp_path / "manifest.json")
    manifest["scenarios"][0]["tolerance"]["rtol"] = 1e9  # disarming
    manifest["scenarios"][0]["tolerance"]["per_key_rtol"]["se"] = 1.0
    (tmp_path / "manifest.json").write_text(
        __import__("json").dumps(manifest)
    )

    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert not ok["ok"]
    # both the global and the per-key refusal are reported
    assert any("rtol(global)" in m["detail"] for m in ok["mismatches"])
    assert any("rtol(se)" in m["detail"] for m in ok["mismatches"])


def test_verify_reports_malformed_manifest_tolerance(tmp_path):
    gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    name = gh.SCENARIOS[0]["name"]
    manifest = gh.load_manifest(tmp_path / "manifest.json")
    manifest["scenarios"][0]["tolerance"]["per_key_rtol"]["se"] = None
    (tmp_path / "manifest.json").write_text(
        __import__("json").dumps(manifest)
    )

    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert not ok["ok"]
    assert any(
        m["scenario"] == name and "malformed tolerance" in m["detail"]
        for m in ok["mismatches"]
    )


def test_verify_reports_unreadable_archive_instead_of_raising(tmp_path):
    """An object-dtype archive must yield a clean mismatch (numpy's
    allow_pickle=False guard), not a crash (review round 1, security)."""
    gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    name = gh.SCENARIOS[0]["name"]
    np.savez(tmp_path / f"{name}.npz", coef_=np.array([{"poison": 1}], dtype=object))

    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert not ok["ok"]
    assert any(
        m["scenario"] == name and "unreadable" in m["detail"]
        for m in ok["mismatches"]
    )


def test_verify_matches_recorded_tolerance_contract(tmp_path):
    """A perturbation within the recorded tolerance must still verify."""
    gh.record(out_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    name = gh.SCENARIOS[0]["name"]
    path = tmp_path / f"{name}.npz"
    with np.load(path, allow_pickle=False) as data:
        arrays = {k: data[k] for k in data.files}
    arrays["coef_"] = arrays["coef_"] * (1 + 1e-12)
    np.savez(path, **arrays)
    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert ok["ok"], ok["mismatches"]
