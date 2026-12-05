"""Pack results/ into one deterministic private archive (spec 0008, AC-4).

    uv run python experiments/0009-thesis-build/pack_results.py [--results results]
        [--out thesis-results.tar.bin]

Writes an uncompressed GNU tar of every run output except model weights (`checkpoints/`, `*.pt`)
and `__pycache__`. The first member is MANIFEST.sha256 (one `<sha256>  <name>` line per file).
Member names are sorted, and every header field that could differ between machines is fixed, so
the same results/ content gives the same bytes on any OS. Prints the archive sha256 and size.
The `.bin` suffix stops Kaggle from unpacking it on upload.
"""
import argparse
import hashlib
import io
import os
import stat
import sys
import tarfile
from pathlib import Path

MANIFEST_NAME = "MANIFEST.sha256"
SKIP_PARTS = ("checkpoints", "__pycache__")
SKIP_SUFFIX = ".pt"
FILE_MODE = 0o644
DIR_MODE = 0o755


class PackError(Exception):
    """A problem with the input tree or the output path. The message names it."""


def skipped(rel):
    """True for weights and caches: any `checkpoints` or `__pycache__` part, or a .pt file."""
    return any(p in SKIP_PARTS for p in rel.parts) or rel.suffix == SKIP_SUFFIX


def collect(results):
    """Sorted (name, kind, path) for every kept member; kind is 'dir' or 'file'.

    Raises PackError on a symlink or any other non regular entry, or when nothing is kept.
    """
    results = Path(results)
    if not results.is_dir():
        raise PackError(f"results folder {results} does not exist")
    members = []
    for dirpath, dirnames, filenames in os.walk(results):
        here = Path(dirpath)
        for name in sorted(dirnames + filenames):
            path = here / name
            rel = path.relative_to(results)
            if skipped(rel):
                continue
            mode = os.lstat(path).st_mode
            if stat.S_ISDIR(mode):
                members.append((rel.as_posix(), "dir", path))
            elif stat.S_ISREG(mode):
                members.append((rel.as_posix(), "file", path))
            else:
                raise PackError(f"{path} is not a regular file or folder (a link?)")
        dirnames[:] = [d for d in dirnames if not skipped((here / d).relative_to(results))]
    if not any(kind == "file" for _, kind, _ in members):
        raise PackError(f"no files to pack in {results}")
    members.sort(key=lambda m: m[0])
    if any(name == MANIFEST_NAME for name, _, _ in members):
        raise PackError(f"results/ already holds a {MANIFEST_NAME}; it is a reserved name")
    return members


def tar_info(name, kind, size=0):
    """A header with every machine specific field fixed (AC-4)."""
    info = tarfile.TarInfo(name)
    info.type = tarfile.DIRTYPE if kind == "dir" else tarfile.REGTYPE
    info.size = size if kind == "file" else 0
    info.mode = DIR_MODE if kind == "dir" else FILE_MODE
    info.mtime = 0
    info.uid = info.gid = 0
    info.uname = info.gname = ""
    info.devmajor = info.devminor = 0
    return info


def pack(results, out):
    """Write the archive to `out` and return (sha256 hex, size in bytes)."""
    results, out = Path(results), Path(out)
    if out.resolve().is_relative_to(results.resolve()):
        raise PackError(f"--out {out} is inside {results}; write the archive elsewhere")
    members = collect(results)
    data = {name: path.read_bytes() for name, kind, path in members if kind == "file"}
    manifest = "".join(f"{hashlib.sha256(b).hexdigest()}  {name}\n"
                       for name, b in sorted(data.items())).encode("utf-8")
    part = out.with_name(out.name + ".part")
    try:
        with tarfile.open(part, "w", format=tarfile.GNU_FORMAT, encoding="utf-8") as tar:
            tar.addfile(tar_info(MANIFEST_NAME, "file", len(manifest)), io.BytesIO(manifest))
            for name, kind, _ in members:
                if kind == "dir":
                    tar.addfile(tar_info(name, "dir"))
                else:
                    tar.addfile(tar_info(name, "file", len(data[name])), io.BytesIO(data[name]))
        os.replace(part, out)
    finally:
        part.unlink(missing_ok=True)
    blob = out.read_bytes()
    return hashlib.sha256(blob).hexdigest(), len(blob)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--results", type=Path, default=Path("results"))
    ap.add_argument("--out", type=Path, default=Path("thesis-results.tar.bin"))
    a = ap.parse_args(argv)
    try:
        digest, size = pack(a.results, a.out)
    except PackError as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"wrote {a.out}")
    print(f"sha256 {digest}")
    print(f"size {size} bytes")
    return 0


if __name__ == "__main__":
    sys.exit(main())
