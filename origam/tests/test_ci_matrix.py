"""Pin the platform matrices of the CI workflows.

pypi.yml builds release wheels for Linux x86_64 and arm64 only - the C
kernels ship for Linux; every other platform installs the pure wheel or
from source and runs the NumPy kernels. ci.yml runs the full test suite
per push on the covered platforms (a wheel build alone only runs
cibuildwheel's short test-command). These tests fail if a matrix
silently loses a platform.
"""

from pathlib import Path

import pytest

try:
    import yaml
except ModuleNotFoundError:  # installed trees without the dev extras
    yaml = None

WORKFLOW = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
WHEELS = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "pypi.yml"
DOCS = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "docs.yml"


def _load_workflow(path):
    if not path.exists():
        pytest.skip("workflow file ships only in the repository")
    if yaml is None:
        pytest.fail(f"PyYAML is missing: the {path.name} pin cannot run")
    return yaml.safe_load(path.read_text(encoding="utf-8"))


def test_platform_matrix():
    workflow = _load_workflow(WORKFLOW)
    matrix = workflow["jobs"]["test"]["strategy"]["matrix"]
    assert matrix["os"] == [
        "ubuntu-latest",
        "ubuntu-24.04-arm",
    ]
    assert matrix["python-version"] == ["3.11", "3.12", "3.13", "3.14", "3.15"]
    assert workflow["jobs"]["test"]["runs-on"] == "${{ matrix.os }}"
    steps = workflow["jobs"]["test"]["steps"]
    setup_uv = next(
        step
        for step in steps
        if str(step.get("uses", "")).startswith("astral-sh/setup-uv")
    )
    assert setup_uv["with"]["enable-cache"] is True
    # the vendor leg is only safe behind these two properties
    on = workflow.get("on", workflow.get(True))  # yaml 1.1 parses on: as True
    assert "pull_request" in on and "pull_request_target" not in on
    assert workflow["permissions"] == {"contents": "read"}
    for name, job in workflow["jobs"].items():
        assert job.get("permissions", workflow["permissions"]) == {
            "contents": "read"
        }, name


def test_docs_only_pushes_skip_ci_and_benchmarks():
    """Merging a bot benchmark PR pushes docs-only changes to main; a
    docs-only change must not re-run the benchmark measurement, or every
    data merge would trigger the next one (the infinite loop observed
    across #38/#42/#43). The benchmarks workflow declares the
    paths-ignore so a docs-only push measures nothing. The CI's push
    trigger carries the same skip; its pull_request trigger deliberately
    does NOT - GitHub applied the PR paths evaluation over-broadly and
    skipped CI on code PRs too (PR #53 ran zero checks)."""
    ignore = {"docs/**", "README.md", "CHANGELOG.md"}
    ci = _load_workflow(
        Path(__file__).resolve().parents[2] / ".github" / "workflows" / "ci.yml"
    )
    on_ci = ci.get("on", ci.get(True))
    assert set(on_ci["push"].get("paths-ignore", [])) == ignore
    assert "paths-ignore" not in (on_ci["pull_request"] or {})
    benchmarks = _load_workflow(
        Path(__file__).resolve().parents[2] / ".github" / "workflows" / "benchmarks.yml"
    )
    on_bench = benchmarks.get("on", benchmarks.get(True))
    assert set(on_bench["push"].get("paths-ignore", [])) == ignore


def test_every_pull_request_is_checked():
    """A pull request stacked on another one is not based on main: with a
    filter on the base it had no check at all (PR #85), and its documentation
    was first built after the merge. Only main is deployed, and no pull
    request may cancel that deployment."""
    for path in (WORKFLOW, DOCS):
        workflow = _load_workflow(path)
        on = workflow.get("on", workflow.get(True))
        assert "pull_request" in on, path.name
        assert "branches" not in (on["pull_request"] or {}), path.name
    assert workflow["concurrency"]["group"] == "docs-${{ github.ref }}"
    assert workflow["jobs"]["deploy"]["if"] == "github.ref == 'refs/heads/main'"


def test_wheel_matrix():
    workflow = _load_workflow(WHEELS)
    matrix = workflow["jobs"]["binary_wheels"]["strategy"]["matrix"]
    assert matrix["os"] == [
        "ubuntu-latest",
        "ubuntu-24.04-arm",
    ]
    assert workflow["jobs"]["binary_wheels"]["runs-on"] == "${{ matrix.os }}"
