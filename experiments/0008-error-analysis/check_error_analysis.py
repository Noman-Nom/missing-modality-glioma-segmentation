"""The check of the error analysis (spec 0007, AC-18).

    uv run python experiments/0008-error-analysis/check_error_analysis.py --fold val
    uv run python experiments/0008-error-analysis/check_error_analysis.py --fold test

Prints PASS, or names each problem and exits 1. It checks a finished results/0008-error-analysis/
<fold>/ folder: its run.json (status ok, the fold, exploratory), the input hashes against
compare-<fold>/run.json and the metrics files, cutpoints_sha256 against cutpoints.json, the row
counts and the AC-6 count rule, that no output CSV header names a p value or a test statistic
(AC-13), that a fresh run with --out into a scratch folder gives byte equal CSV files and, through
make_table.py on both runs, byte equal .tex and figure files (AC-17), that any 0008 file already
under writing/ matches them (a stale one fails, an absent one is fine), and that no subject ID
appears under writing/.

The subject ID scan has two parts. Every generated file under writing/tables/ and writing/figures/
is searched for each subject of this fold as a whole token (no letter, digit or dot touching it).
The whole writing/ tree is searched for a full case ID (BraTS-GLI- and 5 digits). Bare 5 digit
tokens are not searched in hand written files such as refs.bib, where a DOI can hold one.

Reads results and writing files only, so it needs no GPU. It may run before or after make_table.py.
"""
import argparse
import csv
import importlib.util
import io
import re
import sys
import tempfile
from contextlib import redirect_stdout
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cache import sha256_file
from common.runlog import load_run

HERE = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]


def sibling(name):
    """A script of this experiment, loaded from its own file under its own module name. Other
    experiments have a make_table.py too, so a plain import could pick up theirs."""
    spec = importlib.util.spec_from_file_location(f"error_analysis_0008_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ea = sibling("error_analysis")
mt = sibling("make_table")
WRITING = REPO / "writing"
OUTPUT_CSVS = ("size_strata", "failure_rates", "empty_truth", "disagreement", "worst",
               "worst_summary", "claim_map")
FORBIDDEN = ("p_", "stat", "wilcoxon")  # AC-13, in no output CSV header
TEXT_SUFFIXES = {".tex", ".csv", ".bib", ".md", ".txt"}
CASE_ID = re.compile(r"BraTS-GLI-\d{5}")
SIZE_ROWS = mt.SIZE_ROWS  # 144
CASE_ROWS = mt.CASE_ROWS  # 180


def read_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def header(path):
    with open(path, newline="") as f:
        return next(csv.reader(f), [])


def header_problems(paths):
    """AC-13: every CSV header cell that holds p_, stat or wilcoxon."""
    return [f"{p.name}: header {c!r} looks like a p value or a test statistic"
            for p in paths for c in header(p) if any(w in c.lower() for w in FORBIDDEN)]


def record_problems(rec, fold):
    errors = []
    if rec.get("status") != "ok":
        errors.append(f"run.json status is {rec.get('status')!r}, expected 'ok'")
    if rec.get("fold") != fold:
        errors.append(f"run.json fold is {rec.get('fold')!r}, expected {fold!r}")
    if rec.get("exploratory") is not True:
        errors.append("run.json exploratory is not true")
    return errors


def input_problems(rec, fold):
    """The input hashes in run.json against compare-<fold>/run.json and the metrics files."""
    try:
        comp = ea.compare_record(fold)
    except ea.GuardError as e:
        return [str(e)]
    errors = []
    if rec.get("compare_hash") != comp["compare_hash"]:
        errors.append(f"run.json compare_hash differs from compare-{fold}/run.json")
    for key in ea.RUN_IDS:
        if (rec.get("run_ids") or {}).get(key) != comp["run_ids"][key]:
            errors.append(f"{key}: run id differs from compare-{fold}/run.json")
        if (rec.get("eval_sha256") or {}).get(key) != comp["eval_sha256"][key]:
            errors.append(f"{key}: eval_sha256 differs from compare-{fold}/run.json")
        path = ea.CONFIRMATION / "evals" / f"{comp['run_ids'][key]}-{fold}" / "metrics.csv"
        if not path.is_file():
            errors.append(f"{key}: {path} missing")
        elif sha256_file(path) != comp["eval_sha256"][key]:
            errors.append(f"{key}: metrics.csv sha256 differs from compare-{fold}/run.json")
    return errors


def cutpoint_problems(rec):
    if not ea.CUTPOINTS.is_file():
        return [f"{ea.CUTPOINTS} missing"]
    if rec.get("cutpoints_sha256") != sha256_file(ea.CUTPOINTS):
        return ["run.json cutpoints_sha256 differs from the sha256 of cutpoints.json"]
    return []


def count_problems(folder, rec, fold):
    """Row counts and the AC-6 rule on the written CSVs."""
    rows = {n: read_rows(folder / f"{n}.csv") for n in OUTPUT_CSVS}
    errors = []
    if len(rows["size_strata"]) != SIZE_ROWS:
        errors.append(f"size_strata: {len(rows['size_strata'])} rows, expected {SIZE_ROWS}")
    rq1 = ea.CONFIRMATION / f"rq1-{fold}.txt"
    want = mt.CLAIM_ROWS[1] if rq1.is_file() else mt.CLAIM_ROWS[0]
    if len(rows["claim_map"]) != want:
        errors.append(f"claim_map: {len(rows['claim_map'])} rows, expected {want}")
    n_cases = rec.get("n_cases") or ea.compare_record(fold)["n_cases"]
    errors += ea.count_problems(n_cases, rows["size_strata"], rows["failure_rates"],
                                rows["empty_truth"], rows["disagreement"], rows["worst"],
                                rows["worst_summary"])
    return errors


def tables_of(run, out, fold):
    """make_table.py on run into out/tables and out/figures. Returns an error text or None."""
    try:
        with redirect_stdout(io.StringIO()):
            mt.main(["--fold", fold, "--run", str(run), "--out-dir", str(out / "tables"),
                     "--fig-dir", str(out / "figures")])
    except SystemExit as e:
        return f"make_table.py on {run} failed: {e}"
    return None


def file_problems(made, other, what, required):
    """Every file in folder made must have the same bytes in folder other. A file absent from other
    is a problem only when required."""
    errors = []
    for path in sorted(made.iterdir()):
        twin = other / path.name
        if not twin.is_file():
            if required:
                errors.append(f"{what}: {path.name} missing")
        elif twin.read_bytes() != path.read_bytes():
            errors.append(f"{what}: {twin.name} differs from a fresh run")
    return errors


def rerun_problems(folder, fold, writing, scratch):
    """AC-17: a fresh --out run gives byte equal CSVs, and make_table.py on both runs gives byte equal
    tables and figures. A 0008 file already under writing/ must match too (a stale one fails); an
    absent one is fine, so the check can run before make_table.py (spec 0007, build step 6)."""
    fresh = scratch / "run"
    try:
        with redirect_stdout(io.StringIO()):
            ea.run(fold, out=fresh)
    except ea.GuardError as e:
        return [f"fresh run refused: {e}"]
    errors = [f"{n}.csv differs from a fresh run" for n in OUTPUT_CSVS
              if (folder / f"{n}.csv").read_bytes() != (fresh / f"{n}.csv").read_bytes()]
    kept, made = scratch / "kept", scratch / "fresh"
    failed = [e for e in (tables_of(folder, kept, fold), tables_of(fresh, made, fold)) if e]
    if failed:
        return errors + failed
    for d in ("tables", "figures"):
        errors += file_problems(made / d, kept / d, "rerun", required=True)
        errors += file_problems(made / d, writing / d, "writing", required=False)
    errors += header_problems(sorted((made / "figures").glob("*.csv")))
    return errors


def subject_problems(fold, writing):
    """No subject ID under writing/ (see the module note for the two parts)."""
    try:
        _, frames = ea.load_inputs(fold)
    except ea.GuardError as e:
        return [f"subject ID scan skipped, the inputs are refused: {e}"]
    subjects = sorted(set().union(*(set(df["subject"]) for df in frames.values())))
    bare = re.compile(r"(?<![\w.])(" + "|".join(map(re.escape, subjects)) + r")(?!\w)")
    errors = []
    generated = [p for d in ("tables", "figures") for p in sorted((writing / d).rglob("*"))
                 if p.is_file() and p.suffix in TEXT_SUFFIXES]
    for p in generated:
        found = sorted(set(bare.findall(p.read_text(errors="ignore"))))
        if found:
            errors.append(f"{p}: subject IDs {found[:5]}")
    for p in sorted(writing.rglob("*")):
        if p.is_file() and p.suffix in TEXT_SUFFIXES and CASE_ID.search(
                p.read_text(errors="ignore")):
            errors.append(f"{p}: holds a BraTS case ID")
    return errors


def problems(fold, folder, writing, scratch):
    """Every AC-18 problem as text. An empty list is a PASS."""
    if not (folder / "run.json").is_file():
        return [f"{folder / 'run.json'} missing"]
    rec = load_run(folder)
    errors = record_problems(rec, fold)
    if errors:
        return errors
    missing = [n for n in OUTPUT_CSVS if not (folder / f"{n}.csv").is_file()]
    if missing:
        return [f"{folder}: {n}.csv missing" for n in missing]
    errors += input_problems(rec, fold)
    errors += cutpoint_problems(rec)
    errors += count_problems(folder, rec, fold)
    errors += header_problems([folder / f"{n}.csv" for n in OUTPUT_CSVS])
    errors += rerun_problems(folder, fold, writing, scratch)
    errors += subject_problems(fold, writing)
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True, choices=ea.FOLDS)
    ap.add_argument("--run", type=Path, default=None, help="default results/0008-error-analysis/"
                    "<fold>")
    ap.add_argument("--writing", type=Path, default=WRITING, help="default writing/")
    a = ap.parse_args(argv)
    folder = a.run if a.run is not None else ea.RESULTS / a.fold
    with tempfile.TemporaryDirectory(prefix="check-error-analysis-") as tmp:
        errors = problems(a.fold, folder, a.writing, Path(tmp))
    if errors:
        for e in errors:
            print(f"FAIL: {e}")
        return 1
    print(f"PASS: error analysis {a.fold}, counts, hashes, cut points, byte equal rerun, "
          "no p value column, no subject ID under writing/")
    return 0


if __name__ == "__main__":
    sys.exit(main())
