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
    # seeds derive from names: inserting a scenario must not reseed others
    seeds = [gh._seed_for(s) for s in gh.SCENARIOS]
    assert len(set(seeds)) == len(seeds)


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
    (tmp_path / "manifest.json").write_text(
        __import__("json").dumps(manifest)
    )

    ok = gh.verify(archive_dir=tmp_path, manifest_path=tmp_path / "manifest.json")
    assert not ok["ok"]
    assert any("rtol" in m["detail"] for m in ok["mismatches"])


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
