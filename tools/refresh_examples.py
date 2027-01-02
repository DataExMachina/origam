"""Run the code of docs/examples.md and compare or rewrite the summaries below it.

python refresh_examples.py            # exit code 1 if a summary is out of date
python refresh_examples.py --write    # rewrite them
"""

import io
import re
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

path = Path("docs/examples.md")
text = path.read_text(encoding="utf-8")
out, gam, stale = [], None, 0
for block in re.split(r"(^```.*?^```\n)", text, flags=re.S | re.M):
    if block.startswith("```python"):
        scope = {}
        exec(block.removeprefix("```python\n").removesuffix("```\n"), scope)
        gam = scope["gam"]
    elif block.startswith("```\n") and gam is not None:
        buffer = io.StringIO()
        gam.summary(file=buffer)
        lines = [line.rstrip() for line in buffer.getvalue().splitlines()]
        new = "```\n" + "\n".join(lines).rstrip() + "\n```\n"
        if "WARNING" not in block:  # the page quotes the table without its caveat
            new = new[: new.index("\n\nWARNING")] + "\n```\n"
        stale += new != block
        block = new
    out.append(block)
if "--write" in sys.argv:
    path.write_text("".join(out), encoding="utf-8")
print(f"{stale} summary block(s) differed")
sys.exit(stale and "--write" not in sys.argv)
