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
