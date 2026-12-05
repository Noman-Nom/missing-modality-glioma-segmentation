"""Check that the thesis assets match the results and every chapter names its RQ (spec 0008).

    uv run python experiments/0009-thesis-build/check_thesis.py

Milestone 1 covers AC-9 (a), a fresh build into a temporary folder compared byte for byte with
writing/tables/ and writing/figures/, and AC-8 (c), the RQ tag on the first line of every chapter.
Prints PASS or one FAIL: line per problem, exit 1 on any FAIL. Never writes into writing/.
"""
import argparse
import importlib.util
import re
import sys
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
RQ_TAG = re.compile(r"^% RQ: (context|RQ[1-4](, RQ[1-4])*)$")


def sibling(name):
    """A script of this experiment, loaded from its own file under its own module name."""
    spec = importlib.util.spec_from_file_location(f"thesis_build_0009_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def check_assets(root, manifest_path, ba):
    """AC-9 (a): rebuild into a temporary folder and compare with writing/."""
    fails = []
    try:
        manifest = ba.load_manifest(manifest_path)
    except ba.BuildError as e:
        return [f"manifest: {e}"]
    with tempfile.TemporaryDirectory() as tmp:
        stage = Path(tmp) / "stage"
        try:
            expected = ba.stage_assets(root, manifest, stage)
        except ba.BuildError as e:
            return [f"build: {e}"]
        for name in sorted(expected):
            have = root / "writing" / name
            if not have.is_file():
                fails.append(f"{name}: missing in writing/, run build_assets.py")
            elif have.read_bytes() != (stage / name).read_bytes():
                fails.append(f"{name}: differs from a fresh build, run build_assets.py")
    return fails


def rq_tag_ok(path):
    """AC-8: first line, after a UTF-8 BOM and a trailing \\r, is a valid RQ tag."""
    text = path.read_bytes().decode("utf-8", errors="replace").removeprefix("﻿")
    first = text.split("\n", 1)[0].removesuffix("\r")
    return bool(RQ_TAG.match(first))


def check_rq_tags(root):
    chapters = sorted((root / "writing" / "thesis" / "chapters").glob("*.tex"))
    return [f"{p.relative_to(root).as_posix()}: first line is not a valid '% RQ:' tag"
            for p in chapters if not rq_tag_ok(p)]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--repo-root", type=Path, default=REPO)
    ap.add_argument("--manifest", type=Path, default=None)
    a = ap.parse_args(argv)
    ba = sibling("build_assets")
    root = a.repo_root.resolve()
    manifest = a.manifest or root / ba.MANIFEST
    fails = check_assets(root, manifest, ba) + check_rq_tags(root)
    for f in fails:
        print(f"FAIL: {f}")
    if not fails:
        print("PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
