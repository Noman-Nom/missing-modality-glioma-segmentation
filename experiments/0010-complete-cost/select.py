"""The selection rule of the pilot (spec 0009, AC-8): one arm, chosen on val at seed 42, or none.

    uv run python experiments/0010-complete-cost/select.py --runs experiments/0010-complete-cost/runs.toml
Committed with its tests before any pilot val metrics.csv is opened by anything, check_rules
included (AC-8, AC-22), so the rule cannot bend to the pilot numbers. Reads the seed 42 slot of
e1, e3, e8, e9 and e3x from runs.toml, finds each `<run id>-val` eval folder in
results/0010-complete-cost/evals/ first, then results/0007-confirmation/evals/, and runs check_rules
on each before it scores anything. On val, per subject first, values unrounded:
    complete_tcet = mean over subjects of the mean of TC and ET Dice at pattern 1
    incomplete    = mean over subjects of the mean of the 3 regions over patterns 2 to 15
An arm is eligible if its complete_tcet is strictly above E3's and its incomplete is at least E3's
minus FLOOR. The chosen arm is the cheapest eligible arm (cost order e3x, e9, e8) whose
complete_tcet is within TIE of the highest eligible one, or "none". Writes
results/0010-complete-cost/selection.json, byte identical on a second run over the same evals; you
copy it into experiments/0010-complete-cost/selection.json and commit it. Reads no test fold and no
GPU. Exit 0 written, 2 refused (a missing slot, run or eval, a failed check_rules, a different case
set, or select.py not committed), nothing written.
"""
import argparse
import csv
import json
import statistics
import subprocess
import sys
import tomllib
from collections import defaultdict
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cache import sha256_file
from common.data import REGIONS
from common.evaluation import check_rules
from common.missing import PATTERNS
from common.runlog import load_run

REPO = Path(__file__).resolve().parents[2]
SELECT_PATH = "experiments/0010-complete-cost/select.py"
SEED = 42
COMPARATORS = ("e1", "e3")
COST_ORDER = ("e3x", "e9", "e8")  # cheapest first (AC-8)
ARMS = (*COMPARATORS, "e8", "e9", "e3x")
FLOOR = 0.015  # in Dice, the incomplete floor under E3 (AC-8)
TIE = 0.002  # in Dice, the tie width on complete_tcet (AC-8)
TCET = ("TC", "ET")
COMPLETE_IDS = [p.id for p in PATTERNS.values() if not p.missing]  # [1]
INCOMPLETE_IDS = [p.id for p in PATTERNS.values() if p.missing]  # 2 to 15
EVAL_ROOTS = (REPO / "results" / "0010-complete-cost" / "evals",
              REPO / "results" / "0007-confirmation" / "evals")
OUT = REPO / "results" / "0010-complete-cost" / "selection.json"


def scores(rows):
    """(complete_tcet, incomplete) of one eval's metrics rows, per subject first, unrounded."""
    tcet, incomplete = defaultdict(list), defaultdict(list)
    for r in rows:
        p = int(r["pattern_id"])
        if p in COMPLETE_IDS and r["region"] in TCET:
            tcet[r["subject"]].append(float(r["dice"]))
        elif p in INCOMPLETE_IDS:
            incomplete[r["subject"]].append(float(r["dice"]))
    return (statistics.fmean(statistics.fmean(v) for _, v in sorted(tcet.items())),
            statistics.fmean(statistics.fmean(v) for _, v in sorted(incomplete.items())))


def choose(found):
    """(eligible arms in cost order, chosen arm or "none") from {arm: {"complete_tcet",
    "incomplete"}}, which holds e3 and the candidate arms. Each comparison is written as AC-8
    words it: strictly above, at least, within."""
    e3 = found["e3"]
    eligible = [arm for arm in COST_ORDER
                if found[arm]["complete_tcet"] > e3["complete_tcet"]
                and found[arm]["incomplete"] >= e3["incomplete"] - FLOOR]
    if not eligible:
        return [], "none"
    top = max(found[arm]["complete_tcet"] for arm in eligible)
    return eligible, next(arm for arm in eligible if top - found[arm]["complete_tcet"] <= TIE)


def seed_runs(manifest, root):
    """({arm: run folder} of the seed SEED slot of every arm, errors)."""
    try:
        runs = tomllib.loads(Path(manifest).read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        return {}, [f"cannot read {manifest}: {e}"]
    dirs, errors = {}, []
    for arm in ARMS:
        value = runs.get(arm, {}).get(f"seed{SEED}", "") if isinstance(runs.get(arm), dict) else ""
        if not value or not isinstance(value, str):
            errors.append(f"{arm} seed{SEED}: no run in {Path(manifest).name}")
        elif not (Path(root) / value / "run.json").is_file():
            errors.append(f"{arm} seed{SEED}: {value} has no run.json")
        else:
            dirs[arm] = Path(root) / value
    return dirs, errors


def find_eval(run_id, roots):
    """The first `<run id>-val` folder in roots, in order, or None."""
    return next((Path(r) / f"{run_id}-val" for r in roots if (Path(r) / f"{run_id}-val").is_dir()),
                None)


def read_evals(dirs, roots):
    """({arm: (eval folder, metrics rows)}, errors). check_rules runs on every eval before any
    score is taken; one failure anywhere means no score at all."""
    folders, errors = {}, []
    for arm, run_dir in dirs.items():
        run_id = load_run(run_dir)["run_id"]
        folder = find_eval(run_id, roots)
        if folder is None:
            errors.append(f"{arm}: no {run_id}-val eval in {', '.join(str(r) for r in roots)}")
            continue
        problems = check_rules(folder, run_dir)
        errors += [f"{arm} {folder.name}: {p}" for p in problems]
        if not problems and load_run(folder)["fold"] != "val":
            errors.append(f"{arm} {folder.name}: fold is not val")
        folders[arm] = folder
    if errors:
        return {}, errors
    out = {}
    for arm, folder in folders.items():
        with open(folder / "metrics.csv", newline="") as f:
            out[arm] = folder, list(csv.DictReader(f))
    cases = {arm: {r["case"] for r in rows} for arm, (_, rows) in out.items()}
    first, *rest = list(cases)
    errors += [f"{arm}: case set differs from {first}" for arm in rest
               if cases[arm] != cases[first]]
    return ({}, errors) if errors else (out, [])


def code_commit(repo=REPO):
    """(the last commit that changed select.py, problems). Uncommitted edits are a problem,
    because the rule must be in git before it reads a pilot number (AC-8)."""
    git = lambda *args: subprocess.run(["git", "-C", str(repo), *args], capture_output=True,
                                       text=True, check=False)
    commit = git("log", "-1", "--format=%H", "--", SELECT_PATH).stdout.strip()
    if not commit:
        return None, [f"{SELECT_PATH} has no commit; commit it with its tests first"]
    if git("status", "--porcelain", "--", SELECT_PATH).stdout.strip():
        return None, [f"{SELECT_PATH} has uncommitted changes; the rule must be in git first"]
    return commit, []


def selection(evals, commit):
    """The selection.json dict: each arm's two scores, eval id and metrics sha256, then
    eligible, chosen and code_commit."""
    out = {}
    for arm, (folder, rows) in evals.items():
        tcet, incomplete = scores(rows)
        out[arm] = {"complete_tcet": tcet, "incomplete": incomplete,
                    "eval_id": load_run(folder)["eval_id"],
                    "metrics_sha256": sha256_file(folder / "metrics.csv")}
    out["eligible"], out["chosen"] = choose(out)
    out["code_commit"] = commit
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--evals", type=Path, nargs="+", default=list(EVAL_ROOTS),
                    help="eval folders to search, in order")
    ap.add_argument("--root", type=Path, default=REPO, help="the folder that holds results/")
    ap.add_argument("--out", type=Path, default=OUT)
    a = ap.parse_args(argv)
    assert COMPLETE_IDS == [1] and len(INCOMPLETE_IDS) == 14 and set(TCET) <= set(REGIONS)
    commit, errors = code_commit()  # first, so an uncommitted rule opens no eval at all
    if not errors:
        dirs, errors = seed_runs(a.runs, a.root)
    if not errors:
        evals, errors = read_evals(dirs, a.evals)
    for e in errors:
        print(f"FAIL: {e}")
    if errors:
        print("selection refused, nothing written")
        return 2
    result = selection(evals, commit)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    tmp = a.out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
    tmp.replace(a.out)
    for arm in ARMS:
        print(f"{arm}: complete_tcet {result[arm]['complete_tcet']:.6f}, "
              f"incomplete {result[arm]['incomplete']:.6f}")
    print(f"eligible: {', '.join(result['eligible']) or 'none'}; chosen: {result['chosen']}")
    print(f"wrote {a.out}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
