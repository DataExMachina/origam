"""Write the dark variants of the images of the README.

GitHub shows a README on a white or on a dark page, and a <picture> element
picks the file. The site does without: docs/assets/extra.css turns its images
over in the browser. This script does the same to the files, for every
<picture> of the README. Run it when one of these images changes:

    python build_tools/dark_variants.py
"""

import re
from pathlib import Path

import numpy as np
from matplotlib import image

PICTURE = re.compile(r'srcset="([^"]+)">\s*<img src="([^"]+)"')

# CSS "invert(1) hue-rotate(180deg)": light and dark swap, the hues stay
HUE_ROTATE = np.array(
    [[-0.574, 1.430, 0.144], [0.426, 0.430, 0.144], [0.426, 1.430, -0.856]]
)


def dark_png(source, target):
    rgb = np.clip((1 - image.imread(source)[..., :3]) @ HUE_ROTATE.T, 0, 1)
    # the white page is black now: make it transparent
    alpha = rgb.max(axis=-1, keepdims=True)
    rgba = np.concatenate([rgb / np.maximum(alpha, 1e-3), alpha], axis=-1)
    image.imsave(target, np.clip(rgba, 0, 1))


def dark_svg(source, target):
    svg = source.read_text(encoding="utf-8")
    if ".excalidraw" in source.suffixes:
        # without the page and the embedded scene: the light file is the source
        svg = re.sub(r"<!-- payload-start -->.*?<!-- payload-end -->", "", svg)
        svg = re.sub(r'<rect [^>]*fill="#ffffff"></rect>', "", svg, count=1)
        svg = svg.replace("<svg ", '<svg filter="invert(1) hue-rotate(180deg)" ', 1)
    else:
        svg = svg.replace('fill="#000000"', 'fill="#ffffff"')
    target.write_text(svg, encoding="utf-8")


if __name__ == "__main__":
    for target, source in PICTURE.findall(Path("README.md").read_text("utf-8")):
        target, source = Path(target), Path(source)
        target.parent.mkdir(parents=True, exist_ok=True)
        (dark_svg if source.suffix == ".svg" else dark_png)(source, target)
        print(f"wrote {target}")
