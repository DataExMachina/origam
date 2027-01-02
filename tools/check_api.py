"""Look for the docstrings that the built API pages show badly.

uv run --no-sync zensical build --strict
uv run --no-sync python <this folder>/check_api.py    # from the origam repo
"""

import html
import re
import sys
from pathlib import Path

PAGES = ("models", "terms", "families", "utilities")
# what each defect looks like, once it is HTML
DEFECTS = {
    "Sphinx markup shown as text": r"\.\. \w+::|:\w+:(?:<[^>]+>)*<code>|(?<!:)::\s*</p>",
    "code shown as a quotation": r"(?:<blockquote>\s*){3}.*?</blockquote>",
    "bars instead of a list": r"<p>[^<]*\|[^<]*\|[^<]*",
    "nothing after the dash": r"–\s*</(?:p|li)>",  # noqa: RUF001 - the en dash is the defect
}


def text(fragment):
    return " ".join(html.unescape(re.sub(r"<[^>]+>", " ", fragment)).split())


problems = []
for page in PAGES:
    source = Path("site", "api", page, "index.html").read_text(encoding="utf-8")
    article = source[source.index("<article") : source.index("</article>")]
    for part in re.split(r'(?=<h[2-6] id="origam)', article):
        heading = re.match(r'<h[2-6] id="([^"]+)"', part)
        name = heading.group(1) if heading else page
        for defect, pattern in DEFECTS.items():
            for found in re.finditer(pattern, part, flags=re.S):
                problems.append((name, defect, text(found.group())[:70]))
        for code in re.findall(r"<code>(.*?)</code>", part, flags=re.S):
            if re.search(r"\b(array|path|one) - \w", re.sub(r"<[^>]+>", "", code)):
                problems.append((name, "type read as a subtraction", text(code)[:70]))
        # the terms are called through these functions: they need a description
        if name in {f"origam.terms.{f}" for f in ("s", "f", "l", "te")}:
            if "Parameters:" not in text(part):
                problems.append((name, "no list of parameters", ""))

for name, defect, sample in problems:
    print(f"{name:45s} {defect:30s} {sample}")
print(f"{len(problems)} problem(s)")
sys.exit(bool(problems))
