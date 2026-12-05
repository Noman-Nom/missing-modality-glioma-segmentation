"""Unpack the thesis results archive into results/, checking everything first (spec 0008, AC-5).

    uv run python experiments/0009-thesis-build/unpack_results.py --archive <path> \
        --sha256 <hex> [--results results]

Checks, before writing anything: the archive sha256; every member is a regular file or a folder
with a safe, unique relative name; every file matches its MANIFEST.sha256 line and every line has
a file; no target already exists with different bytes or the wrong type. Any failure exits 1 with
nothing written. Then writes the files, skipping ones already there with the same bytes. It never
deletes a file, and MANIFEST.sha256 itself is not written.
"""
import argparse
import hashlib
import io
import os
import sys
import tarfile
from pathlib import Path, PurePosixPath, PureWindowsPath

MANIFEST_NAME = "MANIFEST.sha256"


class UnpackError(Exception):
    """Any check that failed. The message names the member or target."""


def safe_name(name):
    """A relative POSIX name with no `..`, `.` or empty part. Raises UnpackError otherwise."""
    if (not name or name.startswith("/") or "\\" in name
            or PureWindowsPath(name).anchor or PurePosixPath(name).is_absolute()):
        raise UnpackError(f"member {name!r} has an absolute or non POSIX path")
    parts = name.rstrip("/").split("/")
    if any(p in ("", ".", "..") for p in parts):
        raise UnpackError(f"member {name!r} has an empty, '.' or '..' part")
    return "/".join(parts)


def parse_manifest(text):
    """{name: sha256} from `<sha256>  <name>` lines."""
    out = {}
    for line in text.splitlines():
        digest, sep, name = line.partition("  ")
        if not sep or len(digest) != 64 or not name:
            raise UnpackError(f"bad {MANIFEST_NAME} line {line!r}")
        if name in out:
            raise UnpackError(f"{MANIFEST_NAME} lists {name} twice")
        out[name] = digest.lower()
    return out


def read_archive(blob):
    """(folders, {name: bytes}) after the member, name and manifest checks."""
    dirs, files, seen = [], {}, set()
    try:
        with tarfile.open(fileobj=io.BytesIO(blob), mode="r:") as tar:
            for m in tar.getmembers():
                name = safe_name(m.name)
                if name in seen:
                    raise UnpackError(f"member {name} appears twice")
                seen.add(name)
                if m.isdir():
                    dirs.append(name)
                elif m.isreg():
                    files[name] = tar.extractfile(m).read()
                else:
                    raise UnpackError(f"member {name} is not a regular file or folder")
    except tarfile.TarError as e:
        raise UnpackError(f"cannot read the archive: {e}") from e
    if MANIFEST_NAME not in files:
        raise UnpackError(f"the archive has no {MANIFEST_NAME}")
    manifest = parse_manifest(files.pop(MANIFEST_NAME).decode("utf-8"))
    for name, data in files.items():
        if name not in manifest:
            raise UnpackError(f"member {name} has no {MANIFEST_NAME} line")
        if hashlib.sha256(data).hexdigest() != manifest[name]:
            raise UnpackError(f"member {name} does not match its {MANIFEST_NAME} hash")
    for name in manifest:
        if name not in files:
            raise UnpackError(f"{MANIFEST_NAME} lists {name} but the archive has no such file")
    return dirs, files


def check_targets(results, dirs, files):
    """Fail if any target or its parents clash with what is already on disk."""
    results = Path(results)
    if results.exists() and (results.is_symlink() or not results.is_dir()):
        raise UnpackError(f"{results} exists and is not a folder")
    folders = set(dirs)
    for name in files:
        folders.update("/".join(name.split("/")[:i]) for i in range(1, name.count("/") + 1))
    for name in sorted(folders):
        t = results / name
        if t.is_symlink() or (t.exists() and not t.is_dir()):
            raise UnpackError(f"target {t} exists and is not a folder")
    for name, data in files.items():
        t = results / name
        if t.is_symlink() or (t.exists() and not t.is_file()):
            raise UnpackError(f"target {t} exists and is not a regular file")
        if t.is_file() and t.read_bytes() != data:
            raise UnpackError(f"target {t} exists with different bytes")


def unpack(archive, expected_sha256, results):
    """Check everything, then write. Returns (written, already there)."""
    blob = Path(archive).read_bytes()
    digest = hashlib.sha256(blob).hexdigest()
    if digest != expected_sha256.strip().lower():
        raise UnpackError(f"archive sha256 is {digest}, expected {expected_sha256}")
    dirs, files = read_archive(blob)
    check_targets(results, dirs, files)
    results = Path(results)
    written = same = 0
    for name in sorted(dirs):
        (results / name).mkdir(parents=True, exist_ok=True)
    for name in sorted(files):
        t = results / name
        if t.is_file():
            same += 1
            continue
        t.parent.mkdir(parents=True, exist_ok=True)
        part = t.with_name(t.name + ".part")
        part.write_bytes(files[name])
        os.replace(part, t)
        written += 1
    return written, same


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--archive", type=Path, required=True)
    ap.add_argument("--sha256", required=True)
    ap.add_argument("--results", type=Path, default=Path("results"))
    a = ap.parse_args(argv)
    try:
        written, same = unpack(a.archive, a.sha256, a.results)
    except (UnpackError, OSError) as e:
        print(f"ERROR: {e}", file=sys.stderr)
        return 1
    print(f"wrote {written} files, {same} already there with the same bytes, into {a.results}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
