"""Golden-output verification against the committed archives (M4).

The committed goldens under origam/tests/golden/archives/ freeze the
current dense-path outputs. This test re-fits every scenario and
compares, so any numerical drift (e.g. from the M5 solver swap) is
caught by the suite, with per-scenario tolerances recorded in the
manifest.
"""

from origam.tests import golden_harness as gh


def test_committed_goldens_verify():
    result = gh.verify()
    assert result["missing"] == []
    assert result["orphans"] == []
    assert result["unfrozen"] == []
    assert result["ok"], result["mismatches"]


def test_manifest_is_complete():
    manifest = gh.load_manifest()
    names = [s["name"] for s in manifest["scenarios"]]
    assert names == [s["name"] for s in gh.SCENARIOS]
    assert manifest["seed_base"] == gh.SEED_BASE
    assert manifest["git_sha"]
    for scenario in manifest["scenarios"]:
        assert set(scenario["outputs"]) == set(gh.OUTPUT_KEYS)
        # the tolerance semantics must be stated for M5's policy
        assert scenario["tolerance"]["kind"] == "global_relative_max_abs"


def test_recorded_fit_times_within_ci_budget():
    """Recorded fit times must stay under the 60s CI budget."""
    manifest = gh.load_manifest()
    total = sum(s["fit_seconds"] for s in manifest["scenarios"])
    assert total < 60.0, f"golden matrix takes {total:.1f}s (> 60s CI budget)"
