"""Spec 0008 milestone 1: build_assets.py and check_thesis.py on a toy repo in tmp_path.

Toy generators are make_table.py scripts (AC-13) that write the files named on their command
line, so each test controls exactly what a generator produces. No real results are read.
"""
import importlib.util
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1] / "experiments" / "0009-thesis-build"

TOY_GENERATOR = '''"""Toy generator: writes --write <dir>/<name> files with fixed text, then exits --exit."""
import argparse
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--write", action="append", default=[])
ap.add_argument("--exit", type=int, default=0)
ap.add_argument("--text", default="x")
a = ap.parse_args()
for target in a.write:
    Path(target).write_text(f"% toy {Path(target).name}: {a.text}\\n")
sys.exit(a.exit)
'''


def load(name):
    spec = importlib.util.spec_from_file_location(f"t_thesis_{name}", EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ba = load("build_assets")
ct = load("check_thesis")


def toml_list(items):
    return "[" + ", ".join(f'"{i}"' for i in items) + "]"


def generator(gid, args, outputs, script="gen/make_table.py"):
    return (f'[[generator]]\nid = "{gid}"\nscript = "{script}"\nargs = {toml_list(args)}\n'
            f"outputs = {toml_list(outputs)}\n\n")


def number(name, where, column="value", digits=3, file="results/toy/summary.csv"):
    w = ", ".join(f'{k} = "{v}"' for k, v in where.items())
    return (f'[[number]]\nname = "{name}"\nfile = "{file}"\nwhere = {{ {w} }}\n'
            f'column = "{column}"\ndigits = {digits}\n\n')


GOOD_GENERATORS = (
    generator("a", ["--write", "{tables}/a.tex"], ["tables/a.tex"])
    + generator("b", ["--write", "{tables}/b.tex", "--write", "{figures}/b.csv"],
                ["tables/b.tex", "figures/b.csv"])
)
GOOD_NUMBERS = number("Pos", {"arm": "E1"}) + number("Neg", {"arm": "E3"}, digits=2)


@pytest.fixture
def repo(tmp_path):
    (tmp_path / "gen").mkdir()
    (tmp_path / "gen" / "make_table.py").write_text(TOY_GENERATOR)
    (tmp_path / "results" / "toy").mkdir(parents=True)
    (tmp_path / "results" / "toy" / "summary.csv").write_text(
        "arm,value\nE1,0.91464\nE3,-0.008312\nE4,nan\nE5,1\nE5,2\n")
    (tmp_path / "writing").mkdir()
    return tmp_path


def write_manifest(repo, body):
    path = repo / "assets.toml"
    path.write_text(body)
    return path


def run_build(repo, manifest, *extra):
    return ba.main(["--repo-root", str(repo), "--manifest", str(manifest), *extra])


def snapshot(repo):
    """Every file under writing/, relative path to bytes."""
    w = repo / "writing"
    return {p.relative_to(w).as_posix(): p.read_bytes() for p in w.rglob("*") if p.is_file()}


# covers: AC-1, AC-2, AC-3
def test_build_writes_exactly_the_manifest_outputs_and_is_byte_stable(repo):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS)
    assert run_build(repo, m) == 0
    first = snapshot(repo)
    assert set(first) == {"tables/a.tex", "tables/b.tex", "figures/b.csv",
                          "tables/0009-numbers.tex"}
    numbers = first["tables/0009-numbers.tex"].decode()
    assert numbers == (ba.NUMBERS_HEADER + "\n"
                       "\\newcommand{\\resPos}{0.915}\n"
                       "\\newcommand{\\resNeg}{\\ensuremath{-}0.01}\n")
    assert not [p for p in (repo / "writing").iterdir() if p.name.startswith(ba.STAGE_PREFIX)]
    assert run_build(repo, m) == 0
    assert snapshot(repo) == first


# covers: AC-1. Files in writing/tables that the manifest does not own are left alone.
def test_build_leaves_unlisted_existing_files_alone(repo):
    (repo / "writing" / "tables").mkdir()
    (repo / "writing" / "tables" / "old.tex").write_text("keep")
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS)
    assert run_build(repo, m) == 0
    assert (repo / "writing" / "tables" / "old.tex").read_text() == "keep"


# covers: AC-1. A generator that writes an unlisted file, or exits non zero, changes nothing.
@pytest.mark.parametrize("bad", [
    generator("c", ["--write", "{tables}/c.tex", "--write", "{tables}/extra.tex"],
              ["tables/c.tex"]),
    generator("c", ["--write", "{tables}/c.tex", "--exit", "2"], ["tables/c.tex"]),
    generator("c", [], ["tables/c.tex"]),
], ids=["unlisted", "exit-2", "missing"])
def test_failing_generator_leaves_writing_untouched(repo, bad, capsys):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS)
    assert run_build(repo, m) == 0
    before = snapshot(repo)
    m = write_manifest(repo, GOOD_GENERATORS + bad + GOOD_NUMBERS)
    (repo / "gen" / "make_table.py").write_text(TOY_GENERATOR.replace('"x"', '"changed"'))
    assert run_build(repo, m) == 1
    assert "generator c" in capsys.readouterr().err
    assert snapshot(repo) == before
    assert sorted(p.name for p in (repo / "writing").iterdir()) == ["figures", "tables"]


# covers: AC-3
@pytest.mark.parametrize("where,column", [
    ({"arm": "E9"}, "value"),      # 0 rows
    ({"arm": "E5"}, "value"),      # 2 rows
    ({"arm": "E4"}, "value"),      # nan
    ({"arm": "E1"}, "nope"),       # no such column
], ids=["zero-rows", "two-rows", "nan", "no-column"])
def test_bad_number_exits_1_and_writes_nothing(repo, where, column):
    m = write_manifest(repo, GOOD_GENERATORS + number("Bad", where, column=column))
    assert run_build(repo, m) == 1
    assert snapshot(repo) == {}


# covers: AC-3. where values are compared as text, so a TOML integer is refused, not converted.
@pytest.mark.parametrize("body", [
    GOOD_GENERATORS + '[[number]]\nname = "N"\nfile = "results/toy/summary.csv"\n'
    'where = { arm = 1 }\ncolumn = "value"\ndigits = 3\n',
    GOOD_GENERATORS + number("Bad1", {"arm": "E1"}),
    GOOD_GENERATORS + number("Twice", {"arm": "E1"}) + number("Twice", {"arm": "E3"}),
    GOOD_GENERATORS + number("N", {"arm": "E1"}, digits=7),
    GOOD_GENERATORS + number("N", {"arm": "E1"}, file="data/x.csv"),
], ids=["int-where", "digit-in-name", "duplicate-name", "digits-7", "not-results"])
def test_bad_number_definition_is_refused(repo, body):
    with pytest.raises(ba.BuildError):
        ba.load_manifest(write_manifest(repo, body))


# covers: AC-3. An empty where needs a one row CSV.
def test_empty_where_takes_the_single_row(repo):
    (repo / "results" / "toy" / "one.csv").write_text("value\n3.14159\n")
    body = (GOOD_GENERATORS + '[[number]]\nname = "Pi"\nfile = "results/toy/one.csv"\n'
            'where = {}\ncolumn = "value"\ndigits = 0\n')
    assert run_build(repo, write_manifest(repo, body)) == 0
    assert "\\newcommand{\\resPi}{3}" in snapshot(repo)["tables/0009-numbers.tex"].decode()


# covers: AC-1. --only runs one generator, moves only its files, writes no numbers.
def test_only_runs_one_generator(repo):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS)
    assert run_build(repo, m, "--only", "b") == 0
    assert set(snapshot(repo)) == {"tables/b.tex", "figures/b.csv"}
    assert run_build(repo, m, "--only", "zzz") == 1


# covers: AC-13, in both scripts
@pytest.mark.parametrize("bad", [
    generator("x", ["--write", "{tables}/x.tex"], ["tables/x.tex"], script="gen/evaluate.py"),
    generator("x", ["--open-test", "--write", "{tables}/x.tex"], ["tables/x.tex"]),
    generator("x", ["--rerun-reason=r"], ["tables/x.tex"]),
], ids=["evaluate-script", "open-test", "rerun-reason"])
def test_protocol_step_is_refused(repo, bad, capsys):
    m = write_manifest(repo, GOOD_GENERATORS + bad + GOOD_NUMBERS)
    assert run_build(repo, m) == 1
    assert snapshot(repo) == {}
    assert ct.main(["--repo-root", str(repo), "--manifest", str(m)]) == 1
    assert "FAIL: manifest" in capsys.readouterr().out


def chapter(repo, name, first_line):
    folder = repo / "writing" / "thesis" / "chapters"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_bytes(first_line + b"\n\\chapter{x}\n")


# covers: AC-9 (a), AC-8
def test_check_passes_on_a_fresh_build(repo, capsys):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS)
    chapter(repo, "01-a.tex", b"% RQ: RQ1, RQ2")
    chapter(repo, "02-b.tex", b"\xef\xbb\xbf% RQ: context\r")
    assert run_build(repo, m) == 0
    before = snapshot(repo)
    capsys.readouterr()
    assert ct.main(["--repo-root", str(repo), "--manifest", str(m)]) == 0
    assert capsys.readouterr().out == "PASS\n"
    assert snapshot(repo) == before


# covers: AC-9 (a). A stale, missing or failing asset is a FAIL line, not a crash.
def test_check_fails_on_stale_missing_or_failing_assets(repo, capsys):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS)
    assert run_build(repo, m) == 0
    (repo / "writing" / "tables" / "a.tex").write_text("stale")
    (repo / "writing" / "figures" / "b.csv").unlink()
    assert ct.main(["--repo-root", str(repo), "--manifest", str(m)]) == 1
    out = capsys.readouterr().out
    assert "FAIL: tables/a.tex: differs" in out and "FAIL: figures/b.csv: missing" in out
    m = write_manifest(repo, GOOD_GENERATORS
                       + generator("c", ["--exit", "3"], ["tables/c.tex"]) + GOOD_NUMBERS)
    assert ct.main(["--repo-root", str(repo), "--manifest", str(m)]) == 1
    assert "FAIL: build: generator c exited 3" in capsys.readouterr().out


# covers: AC-8
@pytest.mark.parametrize("line", [
    b"% RQ: context, RQ1", b"% RQ: RQ5", b"%RQ: RQ1", b"% RQ: RQ1,RQ2", b"\\chapter{x}",
    b"% RQ: RQ1 ",
])
def test_bad_rq_tag_fails(repo, line, capsys):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS)
    assert run_build(repo, m) == 0
    chapter(repo, "03-bad.tex", line)
    assert ct.main(["--repo-root", str(repo), "--manifest", str(m)]) == 1
    assert "FAIL: writing/thesis/chapters/03-bad.tex" in capsys.readouterr().out


# covers: AC-13 on the real manifest, and its generators all exist (no results needed)
def test_real_manifest_passes_the_guard():
    repo = EXP.parents[1]
    manifest = ba.load_manifest(repo / ba.MANIFEST)
    assert manifest["generator"] and manifest["number"]
    for g in manifest["generator"]:
        assert (repo / g["script"]).is_file()


# ---- milestone 3: full check, final mode, chapter skeleton ----

INDEX = """# Literature index

Prose with a | pipe | that | is not a table.

| Key | Used for | Note | Verified |
|---|---|---|---|
| good2020 | x | none | Verified 2026-12-01 |
| bad2021 | x | none | unverified |

| Key | Other |
|---|---|
| nostatus2022 | verified |
"""
BIB = ("@article{good2020,\n title={A}}\n@article{bad2021,\n title={B}}\n"
       "@inproceedings{noindex2023, title={C}}\n@string{jn = {J}}\n@article{nostatus2022,\n}\n")
PROTOCOL = '[[protocol]]\nvalue = "0.015"\nsource = "spec 0006, cost test margin 0.015"\n\n'


def write_text_chapter(repo, body, name="04-x.tex"):
    folder = repo / "writing" / "thesis" / "chapters"
    folder.mkdir(parents=True, exist_ok=True)
    (folder / name).write_text("% RQ: RQ1\n" + body + "\n")


def built_repo(repo, extra=""):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS + extra)
    assert run_build(repo, m) == 0
    (repo / "writing" / "refs.bib").write_text(BIB)
    (repo / "docs" / "literature").mkdir(parents=True)
    (repo / "docs" / "literature" / "index.md").write_text(INDEX)
    return m


def check(repo, m, *extra):
    return ct.main(["--repo-root", str(repo), "--manifest", str(m), *extra])


# covers: AC-9 (b)
def test_unknown_asset_or_number_name_fails(repo, capsys):
    m = built_repo(repo)
    write_text_chapter(repo, "\\resultinput{tables/a} \\result{Pos} \\result{Neg}\n"
                             "% \\resultinput{tables/<name>} \\result{<name>} in a comment")
    (repo / "writing" / "thesis" / "preamble.tex").write_text(
        "\\newcommand{\\resultinput}[1]{x}\n% \\resultinput{tables/<name>}\n")
    assert check(repo, m) == 0
    write_text_chapter(repo, "\\resultinput{tables/zz} \\resultinput{tables/a.tex} \\result{Nope}")
    assert check(repo, m) == 1
    out = capsys.readouterr().out
    assert "\\resultinput{tables/zz} is not a manifest output" in out
    assert "\\resultinput{tables/a.tex} is not a manifest output" in out
    assert "\\result{Nope} is not a manifest number" in out


# covers: AC-9 (d), comments included, generated assets included
@pytest.mark.parametrize("where", ["chapter-comment", "bib", "toml", "generated"])
def test_case_id_anywhere_fails(repo, where, capsys):
    m = built_repo(repo)
    write_text_chapter(repo, "clean")
    thesis = repo / "writing" / "thesis"
    if where == "chapter-comment":
        write_text_chapter(repo, "% case BraTS-GLI-00002-000")
    elif where == "bib":
        (thesis / "x.bib").write_text("BraTS-GLI-00002-000")
    elif where == "toml":
        (thesis / "x.toml").write_text("BraTS-GLI-00002-000")
    else:
        (repo / "writing" / "figures" / "b.csv").write_text("BraTS-GLI-00002-000\n")
    assert check(repo, m) == 1
    assert "holds a subject case ID (BraTS-GLI-00002-000)" in capsys.readouterr().out


# covers: AC-9 (d) uses the same shape as BRATS_ID_RE (data.py is not imported: torch)
def test_case_id_pattern_matches_data_py():
    src = (EXP.parents[1] / "experiments" / "common" / "data.py").read_text()
    assert r'BRATS_ID_RE = re.compile(r"^BraTS-GLI-(\d{5})-(\d{3})$")' in src
    assert ct.CASE_ID.pattern == r"BraTS-GLI-\d{5}-\d{3}"


FINAL_BAD = [
    ("TODO here", "TODO left"),
    ("50\\% TODO", "TODO left"),
    ("see [CITE?]", "[CITE?] left"),
    ("\\cite{bad2021}", "cited key bad2021 is not verified"),
    ("\\parencite{noindex2023}", "cited key noindex2023 has no row"),
    ("\\textcite*[p.~3]{good2020, missing2024}", "cited key missing2024 is not in"),
    ("\\citeyear{nostatus2022}", "cited key nostatus2022 has no row"),
    ("Dice was 0.916.", "typed number 0.916"),
    ("\\protocol{0.123}", "\\protocol{0.123} is not a [[protocol]] value"),
]


# covers: AC-10, FAIL with --final, WARN without
@pytest.mark.parametrize("body,message", FINAL_BAD, ids=[b for b, _ in FINAL_BAD])
def test_final_rules(repo, body, message, capsys):
    m = built_repo(repo, PROTOCOL)
    write_text_chapter(repo, body)
    capsys.readouterr()
    assert check(repo, m) == 0
    out = capsys.readouterr().out
    assert f"WARN: writing/thesis/chapters/04-x.tex: {message}" in out and out.endswith("PASS\n")
    assert check(repo, m, "--final") == 1
    assert f"FAIL: writing/thesis/chapters/04-x.tex: {message}" in capsys.readouterr().out


# covers: AC-10, what must not be flagged
def test_final_passes_clean_text(repo, capsys):
    m = built_repo(repo, PROTOCOL)
    write_text_chapter(repo, "A margin of \\protocol{0.015}, Dice \\result{Pos}, 12.5 cases, "
                             "\\autocite[see][p.~2]{good2020} and \\citeauthor{good2020}.\n"
                             "% TODO later [CITE?] \\cite{bad2021} 0.999\n"
                             "\\url{https://x.org/v1.234}")
    capsys.readouterr()
    assert check(repo, m, "--final") == 0
    assert capsys.readouterr().out == "PASS\n"


# covers: AC-10, a [[protocol]] entry needs value and source as text
@pytest.mark.parametrize("body", [
    '[[protocol]]\nvalue = "0.015"\n\n', '[[protocol]]\nvalue = 0.015\nsource = "s"\n\n',
    '[[protocol]]\nvalue = "0.015"\nsource = ""\n\n'])
def test_bad_protocol_entry_is_refused(repo, body):
    m = write_manifest(repo, GOOD_GENERATORS + GOOD_NUMBERS + body)
    assert run_build(repo, m) == 1


# covers: AC-6, AC-8, AC-14 on the real chapter files
def test_real_chapters_are_template_free_and_tagged():
    thesis = EXP.parents[1] / "writing" / "thesis"
    files = sorted((thesis / "chapters").glob("*.tex"))
    names = {p.name for p in files}
    assert {"00-abstract.tex", "00-abstract-ru.tex", "01-introduction.tex", "02-background.tex",
            "03-methods.tex", "04-results-rq1.tex", "05-results-rq2.tex",
            "06-error-analysis.tex", "07-discussion.tex", "08-conclusion.tex",
            "A-reproducibility.tex"} <= names
    for p in files:
        text = p.read_text()
        assert ct.rq_tag_ok(p), p.name
        for banned in ("\\documentclass", "\\usepackage", "\\geometry", "\\setmainfont"):
            assert banned not in text, (p.name, banned)
    ru = (thesis / "chapters" / "00-abstract-ru.tex").read_text().splitlines()
    assert len(ru) == 2 and all(line.startswith("%") for line in ru)
    main = (thesis / "main.tex").read_text()
    assert "\\newif\\ifrussianabstract" in main and "\\russianabstracttrue" not in main
    assert "\\ifrussianabstract\\input{chapters/00-abstract-ru}\\fi" in main
    assert "\\nocite{*}" not in main
