"""Pin the platform matrix of .github/workflows/ci.yml.

pypi.yml builds binary wheels for Linux, Apple Silicon, Intel macOS,
and Windows; the ci.yml test matrix is what runs the full suite per push
on the covered platforms (a wheel build alone only runs
cibuildwheel's short test-command). x86_64 macOS is deliberately
uncovered here - Avrea serves arm64 macOS only and the GitHub-hosted
Intel image retires in 2027. This test fails if the matrix silently
loses a platform, e.g. by dropping the Windows image, or if the
vendor leg is allowed to write the shared Actions cache.
"""

from pathlib import Path

import pytest

try:
    import yaml
except ModuleNotFoundError:  # installed trees without the dev extras
    yaml = None

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"


def test_platform_matrix():
    if not WORKFLOW.exists():
        pytest.skip("workflow file ships only in the repository")
    if yaml is None:
        pytest.fail("PyYAML is missing: the platform-matrix pin cannot run")
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    matrix = workflow["jobs"]["test"]["strategy"]["matrix"]
    assert matrix["os"] == [
        "ubuntu-latest",
        "ubuntu-24.04-arm",
        "avrea-macos-26-8-vcpu",
        "windows-latest",
    ]
    assert matrix["python-version"] == ["3.11", "3.12", "3.13", "3.14", "3.15"]
    assert workflow["jobs"]["test"]["runs-on"] == "${{ matrix.os }}"
    # the Avrea leg must not write into the shared Actions cache
    steps = workflow["jobs"]["test"]["steps"]
    setup_uv = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv")
    )
    assert setup_uv["with"]["enable-cache"] == (
        "${{ matrix.os != 'avrea-macos-26-8-vcpu' }}"
    )
    # the vendor leg is only safe behind these two properties
    on = workflow.get("on", workflow.get(True))  # yaml 1.1 parses on: as True
    assert "pull_request" in on and "pull_request_target" not in on
    assert workflow["permissions"] == {"contents": "read"}
    for name, job in workflow["jobs"].items():
        assert job.get("permissions", workflow["permissions"]) == {
            "contents": "read"
        }, name
