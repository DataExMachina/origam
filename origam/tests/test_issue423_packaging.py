"""Regression test for issue #423: datasets must ship in built distributions."""

import shutil
import subprocess
import zipfile
from pathlib import Path

import pytest

import origam


def test_wheel_contains_dataset_csv_files(tmp_path):
    if shutil.which("uv") is None:
        pytest.skip("uv not available")
    repo_root = Path(origam.__file__).resolve().parent.parent
    result = subprocess.run(
        ["uv", "build", "--wheel", "--out-dir", str(tmp_path)],
        cwd=repo_root,
        capture_output=True,
        text=True,
        timeout=300,
    )
    assert result.returncode == 0, result.stderr
    wheels = list(tmp_path.glob("*.whl"))
    assert wheels, "uv build produced no wheel"
    with zipfile.ZipFile(wheels[0]) as zf:
        names = zf.namelist()
    datasets = [n for n in names if "/datasets/" in n and n.endswith(".csv")]
    assert datasets, (
        "no dataset csv files in the wheel "
        f"({len(names)} files shipped); datasets are part of the public API"
    )
