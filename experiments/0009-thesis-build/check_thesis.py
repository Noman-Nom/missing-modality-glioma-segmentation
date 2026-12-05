"""Check that the thesis assets match the results and the chapters follow the rules (spec 0008).

    uv run python experiments/0009-thesis-build/check_thesis.py [--final]

AC-9: (a) a fresh build into a temporary folder, compared byte for byte with writing/tables/ and
writing/figures/; (b) every \\resultinput target is a manifest output and every \\result name a
manifest number; (c) the RQ tag on the first line of every chapter (AC-8); (d) no subject case ID
in the thesis sources or the generated assets. AC-10: no TODO or [CITE?], every cited key in
refs.bib and verified in the literature index, no typed result number, every \\protocol value
listed in assets.toml. These are FAIL lines with --final and WARN lines without. AC-13: the
manifest guard. Prints PASS or one FAIL: line per problem (plus WARN: lines), exit 1 on any FAIL.
Never writes into writing/.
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
# The case ID shape of BRATS_ID_RE in experiments/common/data.py (not imported: it needs torch).
CASE_ID = re.compile(r"BraTS-GLI-\d{5}-\d{3}")
COMMENT = re.compile(r"(?<!\\)%.*")
RESULT_INPUT = re.compile(r"\\resultinput\{([^}]*)\}")
RESULT = re.compile(r"\\result\{([^}]*)\}")
PROTOCOL = re.compile(r"\\protocol\{([^}]*)\}")
CITE = re.compile(r"\\(?:cite|textcite|parencite|autocite|citeauthor|citeyear)\*?"
                  r"(?:\[[^\]]*\])*\{([^}]*)\}")
NOT_NUMBERS = re.compile(r"\\(result|protocol|url)\{[^}]*\}")
TYPED_NUMBER = re.compile(r"\d+\.\d{2,}")
BIB_ENTRY = re.compile(r"^\s*@(\w+)\s*\{\s*([^,\s]+)\s*,", re.MULTILINE)
SCANNED = ("*.tex", "*.bib", "*.toml")


def sibling(name):
    """A script of this experiment, loaded from its own file under its own module name."""
    spec = importlib.util.spec_from_file_location(f"thesis_build_0009_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def strip_comments(text):
    """Drop everything from an unescaped % to the end of each line."""
    return "\n".join(COMMENT.sub("", line) for line in text.split("\n"))


def rel(root, path):
    return Path(path).relative_to(root).as_posix()


def outputs_of(manifest, ba):
    """Every manifest output as tables/<f> or figures/<f>, the numbers file included."""
    names = {o for g in manifest["generator"] for o in g["outputs"]}
    return names | {f"tables/{ba.NUMBERS}"}


def check_assets(root, manifest, ba):
    """AC-9 (a): rebuild into a temporary folder and compare with writing/."""
    fails = []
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


def thesis_tex(root):
    return sorted((root / "writing" / "thesis").rglob("*.tex"))


def check_names(root, manifest, ba):
    """AC-9 (b): asset and number names used in the thesis exist in the manifest."""
    outputs = outputs_of(manifest, ba)
    numbers = {n["name"] for n in manifest["number"]}
    fails = []
    for path in thesis_tex(root):
        text = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        for target in RESULT_INPUT.findall(text):
            if f"{target}.tex" not in outputs:
                fails.append(f"{rel(root, path)}: \\resultinput{{{target}}} is not a manifest "
                             "output")
        for name in RESULT.findall(text):
            if name not in numbers:
                fails.append(f"{rel(root, path)}: \\result{{{name}}} is not a manifest number")
    return fails


def rq_tag_ok(path):
    """AC-8: first line, after a UTF-8 BOM and a trailing \\r, is a valid RQ tag."""
    text = path.read_bytes().decode("utf-8", errors="replace").removeprefix("\ufeff")
    first = text.split("\n", 1)[0].removesuffix("\r")
    return bool(RQ_TAG.match(first))


def chapters(root):
    return sorted((root / "writing" / "thesis" / "chapters").glob("*.tex"))


def check_rq_tags(root):
    return [f"{rel(root, p)}: first line is not a valid '% RQ:' tag"
            for p in chapters(root) if not rq_tag_ok(p)]


def check_case_ids(root, manifest, ba):
    """AC-9 (d): no subject case ID in thesis sources or generated assets (comments included)."""
    paths = {p for pattern in SCANNED for p in (root / "writing" / "thesis").rglob(pattern)}
    if manifest is not None:
        paths |= {root / "writing" / o for o in outputs_of(manifest, ba)}
    fails = []
    for path in sorted(p for p in paths if p.is_file()):
        hit = CASE_ID.search(path.read_text(encoding="utf-8", errors="replace"))
        if hit:
            fails.append(f"{rel(root, path)}: holds a subject case ID ({hit.group(0)})")
    return fails


def bib_keys(path):
    """Entry keys in a .bib file, skipping @comment, @string and @preamble."""
    text = Path(path).read_text(encoding="utf-8", errors="replace")
    return {key for kind, key in BIB_ENTRY.findall(text)
            if kind.lower() not in ("comment", "string", "preamble")}


def verified_keys(path):
    """{key: verified?} from the markdown tables of the literature index (AC-10).

    The key is the first column; the status is the column headed Verified. A table with no
    Verified column adds no key. Prose outside tables is not read.
    """
    rows = {}
    lines = Path(path).read_text(encoding="utf-8").splitlines()
    col = None
    for i, line in enumerate(lines):
        s = line.strip()
        if not s.startswith("|"):
            col = None
            continue
        cells = [c.strip() for c in s.strip("|").split("|")]
        nxt = lines[i + 1].strip() if i + 1 < len(lines) else ""
        if col is None:
            if re.fullmatch(r"\|?\s*:?-{3,}.*", nxt):  # a header row, the separator follows
                heads = [c.lower() for c in cells]
                col = heads.index("verified") if "verified" in heads else -1
            continue
        if col < 0 or set(s) <= set("|-: "):
            continue
        if len(cells) > col and cells[0]:
            rows[cells[0]] = cells[col].strip().lower().startswith("verified")
    return rows


def check_final(root, manifest, bib, index):
    """AC-10: chapter rules. Returns problem lines; the caller makes them FAIL or WARN."""
    problems = []
    keys = bib_keys(bib) if bib.is_file() else set()
    status = verified_keys(index) if index.is_file() else {}
    allowed = {str(p.get("value")) for p in (manifest or {}).get("protocol", [])}
    for path in chapters(root):
        name = rel(root, path)
        text = strip_comments(path.read_text(encoding="utf-8", errors="replace"))
        if "TODO" in text:
            problems.append(f"{name}: TODO left in the text")
        if "[CITE?]" in text:
            problems.append(f"{name}: [CITE?] left in the text")
        for group in CITE.findall(text):
            for key in (k.strip() for k in group.split(",")):
                if not key:
                    continue
                if key not in keys:
                    problems.append(f"{name}: cited key {key} is not in writing/refs.bib")
                elif key not in status:
                    problems.append(f"{name}: cited key {key} has no row in the literature index")
                elif not status[key]:
                    problems.append(f"{name}: cited key {key} is not verified")
        for value in PROTOCOL.findall(text):
            if value not in allowed:
                problems.append(f"{name}: \\protocol{{{value}}} is not a [[protocol]] value in "
                                "assets.toml")
        for hit in TYPED_NUMBER.findall(CITE.sub("", NOT_NUMBERS.sub("", text))):
            problems.append(f"{name}: typed number {hit}, use \\result{{...}} or \\protocol{{...}}")
    return problems


def run(root, manifest_path, final, index):
    """(fails, warns) for the whole check."""
    ba = sibling("build_assets")
    fails, warns = [], []
    try:
        manifest = ba.load_manifest(manifest_path)
    except ba.BuildError as e:
        manifest = None
        fails.append(f"manifest: {e}")
    if manifest is not None:
        fails += check_assets(root, manifest, ba) + check_names(root, manifest, ba)
    fails += check_rq_tags(root) + check_case_ids(root, manifest, ba)
    final_problems = check_final(root, manifest, root / "writing" / "refs.bib", index)
    (fails if final else warns).extend(final_problems)
    return fails, warns


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--final", action="store_true")
    ap.add_argument("--repo-root", type=Path, default=REPO)
    ap.add_argument("--manifest", type=Path, default=None)
    ap.add_argument("--literature-index", type=Path, default=None)
    a = ap.parse_args(argv)
    root = a.repo_root.resolve()
    manifest = a.manifest or root / "experiments" / "0009-thesis-build" / "assets.toml"
    index = a.literature_index or root / "docs" / "literature" / "index.md"
    fails, warns = run(root, manifest, a.final, index)
    for w in warns:
        print(f"WARN: {w}")
    for f in fails:
        print(f"FAIL: {f}")
    if not fails:
        print("PASS")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
