"""Regression test: the CI writing-pdf job failed with "I can't find file 'Arial'"
(run 47511675344). proposal.tex asked for Arial with no fallback, and the runner has
only the Liberation fonts. Every Microsoft font a CI built document asks for must sit
inside \\IfFontExistsTF with a Liberation fallback.
"""

import re
from pathlib import Path

WRITING = Path(__file__).resolve().parents[1] / "writing"
# documents CI builds (see .github/workflows/ci.yml)
CI_BUILT = [WRITING / "proposal" / "proposal.tex", WRITING / "thesis" / "preamble.tex"]
MS_FONTS = ("Times New Roman", "Arial")
FONT_CMD = re.compile(r"\\(?:setmainfont|setsansfont|newfontfamily\\\w+)\{([^}]*)\}")


def test_microsoft_fonts_have_a_fallback():
    bad = []
    for tex in CI_BUILT:
        for n, line in enumerate(tex.read_text(encoding="utf-8").splitlines(), 1):
            code = line.split("%", 1)[0]
            for font in FONT_CMD.findall(code):
                if font in MS_FONTS and not re.search(
                    r"\\IfFontExistsTF\{" + re.escape(font) + r"\}.*Liberation", code
                ):
                    bad.append(f"{tex.relative_to(WRITING)}:{n} {font}")
    assert not bad, f"Microsoft font with no Liberation fallback: {bad}"


def test_ci_does_not_patch_fonts_with_sed():
    ci = (WRITING.parent / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    assert "sed -i" not in ci, "font fallbacks belong in the .tex files, not a CI sed patch"
