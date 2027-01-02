"""Run the code of the figures again, and compare with the reference files.

    uv run --no-sync python <this folder>/check_figures.py    # from the origam repo

The scripts of examples/ write into a temporary folder: the repository does
not move. "same bytes" on the machine that drew the references; elsewhere the
last decimals of a curve can move a pixel, so a small difference is accepted.
Another version of matplotlib draws the texts differently: use the locked one.
"""

import subprocess
import sys
import tempfile
from pathlib import Path

import matplotlib
from matplotlib.testing.compare import compare_images
from matplotlib.testing.exceptions import ImageComparisonFailure

SCRIPTS = (
    "basic_gam_regression",
    "linear_vs_gam",
    "wage_gam",
    "default_gam",
    "chicago_gam",
    "sklearn_classification",
    "sklearn_pipeline",
)
reference = Path(__file__).resolve().parents[1] / "docs" / "figures"
examples = Path("examples").resolve()
drawn_with = "3.11.2"
if matplotlib.__version__ != drawn_with:
    sys.exit(f"matplotlib {drawn_with} drew the references: run uv sync --locked")
wrong = 0

with tempfile.TemporaryDirectory() as folder:
    drawn = Path(folder) / "docs" / "figures"
    drawn.mkdir(parents=True)
    for script in SCRIPTS:
        command = [sys.executable, str(examples / f"{script}.py")]
        run = subprocess.run(command, cwd=folder, capture_output=True, text=True)  # noqa: S603 - fixed argv, no input
        if run.returncode:
            sys.exit(f"{script}.py failed:\n{run.stderr}")
    for path in sorted(reference.glob("*.png")):
        new = drawn / path.name
        if new.read_bytes() == path.read_bytes():
            print(f"{path.name:22s} same bytes")
            continue
        try:
            # root mean square over the pixels, on a scale of 255
            report = compare_images(str(path), str(new), tol=2, in_decorator=True)
            verdict = f"DIFFERENT, {report['rms']:.1f}" if report else "same picture"
        except ImageComparisonFailure:
            verdict = "DIFFERENT, another size"
        wrong += verdict != "same picture"
        print(f"{path.name:22s} {verdict}")

sys.exit(wrong > 0)
