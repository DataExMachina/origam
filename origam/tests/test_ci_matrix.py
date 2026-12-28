"""Pin the platform matrix of .github/workflows/platform-tests.yml.

pypi.yml builds binary wheels for Apple Silicon, Intel macOS, and
Windows; the platform-tests jobs are what run the full suite on those
platforms (a wheel build alone only runs cibuildwheel's short
test-command). This test fails if the matrix silently loses a
platform, e.g. by dropping the Intel image or following macos-latest
onto an architecture the wheels do not cover, or if the vendor leg is
allowed to write the shared Actions cache.
"""

from pathlib import Path

import pytest

try:
    import yaml
except ModuleNotFoundError:  # installed trees without the dev extras
    yaml = None

WORKFLOW = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "platform-tests.yml"
)


def test_platform_matrix():
    if not WORKFLOW.exists():
        pytest.skip("workflow file ships only in the repository")
    if yaml is None:
        pytest.fail("PyYAML is missing: the platform-matrix pin cannot run")
    workflow = yaml.safe_load(WORKFLOW.read_text(encoding="utf-8"))
    matrix = workflow["jobs"]["test"]["strategy"]["matrix"]
    assert matrix["os"] == [
        "avrea-macos-26-8-vcpu",
        "macos-15-intel",
        "windows-latest",
    ]
    assert matrix["python-version"] == ["3.11", "3.15"]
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
