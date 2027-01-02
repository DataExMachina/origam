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
SPEED = Path(__file__).resolve().parents[2] / ".github" / "workflows" / "speed.yml"
BENCHMARKS = (
    Path(__file__).resolve().parents[2] / ".github" / "workflows" / "benchmarks.yml"
)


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


def test_docs_only_pushes_skip_ci():
    """A docs-only push to main changes no code: the push trigger of the CI
    skips it. Its pull_request trigger deliberately does NOT - GitHub applied
    the PR paths evaluation over-broadly and skipped CI on code PRs too
    (PR #53 ran zero checks)."""
    ci = _load_workflow(WORKFLOW)
    on_ci = ci.get("on", ci.get(True))
    assert set(on_ci["push"].get("paths-ignore", [])) == {
        "docs/**",
        "README.md",
        "CHANGELOG.md",
    }
    assert "paths-ignore" not in (on_ci["pull_request"] or {})


def test_the_benchmark_starts_by_hand():
    """Started by pushes, it measured its own data merges in a loop
    (#38/#42/#43), skipped the merges that waited, and ran after changes of
    AGENTS.md. Several machines measure one commit, because the ratio depends
    on the processor."""
    workflow = _load_workflow(BENCHMARKS)
    on = workflow.get("on", workflow.get(True))
    assert set(on) == {"workflow_dispatch"}
    measure, publish = workflow["jobs"]["measure"], workflow["jobs"]["publish"]
    assert len(measure["strategy"]["matrix"]["machine"]) == 5
    assert publish["needs"] == "measure"
    # the measurement runs code from PyPI: it must not find a token that can
    # write, neither in its permissions nor in .git/config
    assert workflow["permissions"] == {"contents": "read"}
    assert "permissions" not in measure
    checkout = measure["steps"][0]
    assert checkout["uses"].startswith("actions/checkout@")
    assert checkout["with"]["persist-credentials"] is False
    assert not any("pip" in step.get("run", "") for step in publish["steps"])
    assert not any("uv" in step.get("run", "").split() for step in publish["steps"])


def test_the_speed_check_times_both_versions_on_one_machine():
    """Two runners differ more than two versions of origam do. The base of the
    pull request is the first parent of the commit that GitHub checks out. The
    job starts on every pull request, and ends at once when the code does not
    change: a path filter would leave a required check waiting for ever."""
    workflow = _load_workflow(SPEED)
    on = workflow.get("on", workflow.get(True))
    assert on == {"pull_request": None}
    assert workflow["permissions"] == {"contents": "read"}
    (job,) = workflow["jobs"].values()
    assert "strategy" not in job and "permissions" not in job
    checkout = job["steps"][0]
    assert checkout["with"] == {"fetch-depth": 2, "persist-credentials": False}
    commands = "\n".join(step.get("run", "") for step in job["steps"])
    assert "git worktree add ../before HEAD^1" in commands
    assert "benchmarks/compare_versions.py" in commands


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
