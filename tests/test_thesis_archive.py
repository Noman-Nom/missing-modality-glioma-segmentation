"""Spec 0008 milestone 2: pack_results.py and unpack_results.py on a toy results/ in tmp_path.

Each bad archive is passed with its own true sha256, so every refusal test reaches the one check
it is about instead of stopping at the archive hash. Refusals compare the whole target tree.
"""
import hashlib
import importlib.util
import io
import os
import tarfile
from pathlib import Path

import pytest

EXP = Path(__file__).resolve().parents[1] / "experiments" / "0009-thesis-build"


def load(name):
    spec = importlib.util.spec_from_file_location(f"t_archive_{name}", EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


pk = load("pack_results")
up = load("unpack_results")


@pytest.fixture
def results(tmp_path):
    r = tmp_path / "results"
    run = r / "0003-baseline" / "20261103-023817-f9b3afb6"
    (run / "checkpoints").mkdir(parents=True)
    (run / "checkpoints" / "best.pt").write_bytes(b"weights")
    (run / "run.json").write_text('{"status": "ok"}\n')
    (run / "stray.pt").write_bytes(b"more weights")
    (r / "0007-confirmation" / "compare-val").mkdir(parents=True)
    (r / "0007-confirmation" / "compare-val" / "summary.csv").write_text("arm,value\nE1,0.9\n")
    (r / "0007-confirmation" / "__pycache__").mkdir()
    (r / "0007-confirmation" / "__pycache__" / "x.pyc").write_bytes(b"cache")
    (r / "aaa").mkdir()
    (r / "aaa" / ("long" * 30 + ".csv")).write_text("x\n")  # over 100 chars: a GNU long name
    (r / ".gitkeep").write_text("")
    return r


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def tree(root):
    """Every path under root, relative path to bytes (None for folders)."""
    root = Path(root)
    if not root.exists():
        return {}
    return {p.relative_to(root).as_posix(): (p.read_bytes() if p.is_file() else None)
            for p in root.rglob("*")}


def touch_all(root, t):
    for p in Path(root).rglob("*"):
        os.utime(p, (t, t), follow_symlinks=False)


# covers: AC-4 (same bytes whatever the file times, weights and caches left out, fixed headers)
def test_pack_is_byte_stable_and_skips_weights(results, tmp_path):
    a, b = tmp_path / "a.tar.bin", tmp_path / "b.tar.bin"
    touch_all(results, 1_000_000)
    digest_a, size_a = pk.pack(results, a)
    touch_all(results, 2_000_000)
    digest_b, size_b = pk.pack(results, b)
    assert a.read_bytes() == b.read_bytes()
    assert (digest_a, size_a) == (digest_b, size_b) == (sha(a), a.stat().st_size)
    raw = a.read_bytes()
    assert b"PaxHeader" not in raw and b"weights" not in raw and b"cache" not in raw
    with tarfile.open(a) as tar:
        members = tar.getmembers()
    names = [m.name for m in members]
    assert names[0] == pk.MANIFEST_NAME
    assert names[1:] == sorted(names[1:])
    assert not any("checkpoints" in n or n.endswith(".pt") or "__pycache__" in n for n in names)
    assert "aaa/" + "long" * 30 + ".csv" in names
    for m in members:
        assert (m.mtime, m.uid, m.gid, m.uname, m.gname) == (0, 0, 0, "", "")
        assert (m.devmajor, m.devminor) == (0, 0)
        assert m.mode == (0o755 if m.isdir() else 0o644)
        assert m.isdir() or m.isreg()
    with tarfile.open(a) as tar:
        manifest = tar.extractfile(pk.MANIFEST_NAME).read().decode()
    lines = manifest.splitlines()
    assert [ln.split("  ", 1)[1] for ln in lines] == sorted(ln.split("  ", 1)[1] for ln in lines)
    assert f"{sha(results / '.gitkeep')}  .gitkeep" in lines
    assert len(lines) == sum(1 for m in members if m.isreg()) - 1


# covers: AC-4 (refusals)
def test_pack_refuses_links_inside_out_and_empty(results, tmp_path, capsys):
    out = tmp_path / "x.tar.bin"
    assert pk.main(["--results", str(results), "--out", str(results / "in.tar.bin")]) == 1
    (results / "link.csv").symlink_to(results / ".gitkeep")
    assert pk.main(["--results", str(results), "--out", str(out)]) == 1
    (results / "link.csv").unlink()
    (results / "linkdir").symlink_to(results / "aaa", target_is_directory=True)
    assert pk.main(["--results", str(results), "--out", str(out)]) == 1
    empty = tmp_path / "empty"
    (empty / "checkpoints").mkdir(parents=True)
    (empty / "checkpoints" / "best.pt").write_bytes(b"w")
    assert pk.main(["--results", str(empty), "--out", str(out)]) == 1
    assert not out.exists() and not list(tmp_path.glob("*.part"))
    assert capsys.readouterr().err.count("ERROR:") == 4


# covers: AC-4, AC-5 (round trip, rerun, printed hash)
def test_round_trip_and_rerun(results, tmp_path, capsys):
    arc = tmp_path / "r.tar.bin"
    assert pk.main(["--results", str(results), "--out", str(arc)]) == 0
    assert f"sha256 {sha(arc)}" in capsys.readouterr().out
    target = tmp_path / "fresh"
    assert up.main(["--archive", str(arc), "--sha256", sha(arc), "--results", str(target)]) == 0
    expected = {k: v for k, v in tree(results).items()
                if not ("checkpoints" in k or k.endswith(".pt") or "__pycache__" in k)}
    assert tree(target) == expected
    assert up.main(["--archive", str(arc), "--sha256", sha(arc).upper(),
                    "--results", str(target)]) == 0
    assert "wrote 0 files" in capsys.readouterr().out
    assert not (target / pk.MANIFEST_NAME).exists()


def build_tar(entries):
    """A hand built archive. entries: (name, bytes or None for a folder, type override)."""
    buf = io.BytesIO()
    with tarfile.open(fileobj=buf, mode="w", format=tarfile.GNU_FORMAT) as tar:
        for name, data, kind in entries:
            info = tarfile.TarInfo(name)
            if kind == "link":
                info.type, info.linkname = tarfile.SYMTYPE, "/etc/passwd"
                tar.addfile(info)
            elif data is None:
                info.type = tarfile.DIRTYPE
                tar.addfile(info)
            else:
                info.size = len(data)
                tar.addfile(info, io.BytesIO(data))
    return buf.getvalue()


def manifest_entry(files):
    text = "".join(f"{hashlib.sha256(d).hexdigest()}  {n}\n" for n, d in sorted(files.items()))
    return (up.MANIFEST_NAME, text.encode(), None)


GOOD = {"run/a.csv": b"a\n", "run/b.json": b"{}\n"}


def bad_archives():
    yield "flipped byte", [manifest_entry(GOOD), ("run/a.csv", b"b\n", None),
                           ("run/b.json", GOOD["run/b.json"], None)]
    yield "dotdot", [manifest_entry({"../x": b"x"}), ("../x", b"x", None)]
    yield "absolute", [manifest_entry({"/tmp/x": b"x"}), ("/tmp/x", b"x", None)]
    yield "symlink", [manifest_entry(GOOD), *[(n, d, None) for n, d in GOOD.items()],
                      ("run/l", None, "link")]
    yield "duplicate", [manifest_entry(GOOD), *[(n, d, None) for n, d in GOOD.items()],
                        ("run/a.csv", GOOD["run/a.csv"], None)]
    yield "no manifest", [(n, d, None) for n, d in GOOD.items()]
    yield "file without line", [manifest_entry({"run/a.csv": GOOD["run/a.csv"]}),
                                *[(n, d, None) for n, d in GOOD.items()]]
    yield "line without file", [manifest_entry(GOOD), ("run/a.csv", GOOD["run/a.csv"], None)]


@pytest.mark.parametrize("label,entries", list(bad_archives()), ids=[b[0] for b in bad_archives()])
# covers: AC-5 (each check on its own, nothing written)
def test_unpack_refuses_bad_archives(tmp_path, label, entries, capsys):
    arc = tmp_path / "bad.tar.bin"
    arc.write_bytes(build_tar(entries))
    target = tmp_path / "results"
    (target / "keep").mkdir(parents=True)
    (target / "keep" / "old.csv").write_text("old\n")
    before = tree(target)
    assert up.main(["--archive", str(arc), "--sha256", sha(arc), "--results", str(target)]) == 1
    assert tree(target) == before
    assert not (tmp_path / "x").exists()
    assert "ERROR:" in capsys.readouterr().err


# covers: AC-5 (archive hash, clashing targets, nothing written)
@pytest.mark.parametrize("clash", ["wrong hash", "different bytes", "folder where file goes",
                                   "file where folder goes"])
def test_unpack_refuses_wrong_hash_and_clashes(tmp_path, clash):
    arc = tmp_path / "good.tar.bin"
    arc.write_bytes(build_tar([manifest_entry(GOOD), ("run", None, None),
                               *[(n, d, None) for n, d in GOOD.items()]]))
    target = tmp_path / "results"
    target.mkdir()
    digest = sha(arc)
    if clash == "wrong hash":
        digest = "0" * 64
    elif clash == "different bytes":
        (target / "run").mkdir()
        (target / "run" / "a.csv").write_text("changed\n")
    elif clash == "folder where file goes":
        (target / "run" / "a.csv").mkdir(parents=True)
    else:
        (target / "run").write_text("a file\n")
    before = tree(target)
    assert up.main(["--archive", str(arc), "--sha256", digest, "--results", str(target)]) == 1
    assert tree(target) == before


# covers: AC-4 (default --out is gitignored)
def test_archive_suffix_is_gitignored():
    gitignore = (EXP.parents[1] / ".gitignore").read_text().splitlines()
    assert "*.tar.bin" in gitignore
