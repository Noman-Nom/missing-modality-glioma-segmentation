"""Regression test: GitHub refuses a workflow that calls hashFiles() in a job level `if:`.

Every push failed in 0 s with "Unrecognized function: 'hashFiles'" (run 47456386620),
so no CI job ever ran. hashFiles() is only available inside steps.
"""

import re
from pathlib import Path

WORKFLOWS = Path(__file__).resolve().parents[1] / ".github" / "workflows"


def test_no_hashfiles_in_job_level_if():
    hits = []
    for wf in sorted(WORKFLOWS.glob("*.yml")):
        for n, line in enumerate(wf.read_text(encoding="utf-8").splitlines(), 1):
            # a job key sits at 2 spaces, so its own `if:` sits at 4 spaces
            if re.match(r"^    if:.*hashFiles\(", line):
                hits.append(f"{wf.name}:{n}")
    assert not hits, f"hashFiles() in a job level if: {hits}"
