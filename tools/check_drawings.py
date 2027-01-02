"""Compare the drawings of excalidraw/out/ with the reference files.

    python <this folder>/check_drawings.py    # after "node render.mjs"

Another browser or another system can measure a text a hundredth of a pixel
wider: the shapes must be the same, and no coordinate may move by half a pixel.
"""

import re
import sys
from pathlib import Path

NUMBER = re.compile(r"-?\d+(?:\.\d+)?(?:e-?\d+)?")
references = Path(__file__).resolve().parents[1] / "docs" / "figures"
renders = Path(__file__).resolve().parents[1] / "excalidraw" / "out"
wrong = 0


def shapes(path):
    svg = path.read_text(encoding="utf-8")
    # the embedded scene and fonts say the same thing in a compressed form
    svg = re.sub(r"<!-- payload-start -->.*?<!-- payload-end -->", "", svg, flags=re.S)
    svg = re.sub(r"data:[^)\"']+", "", svg)
    return NUMBER.sub("#", svg), [float(number) for number in NUMBER.findall(svg)]


for path in sorted(references.glob("*.excalidraw.svg")):
    new = renders / path.name
    if new.read_bytes() == path.read_bytes():
        print(f"{path.name:30s} same bytes")
        continue
    (old_text, old), (new_text, numbers) = shapes(path), shapes(new)
    same = old_text == new_text
    gap = max((abs(a - b) for a, b in zip(old, numbers)), default=0) if same else None
    wrong += not same or gap >= 0.5
    print(
        f"{path.name:30s} "
        + (f"same shapes, {gap:.3f} px at most" if same else "DIFFERENT")
    )

sys.exit(wrong > 0)
