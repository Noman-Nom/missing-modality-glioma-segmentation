"""The second test look of the complete input cost study (spec 0009, AC-12, AC-23, AC-25).

    uv run python experiments/0010-complete-cost/open_test.py --run <runs.toml path of a new arm run> \
        --fold test --open-test
    uv run python experiments/0010-complete-cost/open_test.py --run <E3 seed 42 run> --fold val \
        --proof --out <scratch folder>

--fold test scores one new arm run (E8, E9 or E3x) on the test fold, into
results/0010-complete-cost/evals/<run id>-test/, only if every rule of the AC-23 gate holds. The
gate runs before any case list, cache file or weight is read; a refusal prints every failed rule
under "test gate, nothing read" and exits 2. --run must be the path runs.toml holds for that slot
(after --root), never an input folder elsewhere. A finished test folder is refused outright (no
--rerun-reason on test: that would be a second look); an unfinished one resumes at the same commit.

--fold val --proof runs the same scoring body on val with no gate, into a scratch folder outside
results/, then checks every row against the 0007-confirmation val eval of the same run (AC-25:
Dice within 0.0001, HD95 within 0.01 mm, pred_ml within 0.1 mL). Exit 1 on any difference. Run it
on the T4, the GPU of the reference. Real val evals of new arms use 0004-missing-eval/evaluate.py.

gate_problems() and site_problems() are also called by compare_v2.py --preflight (AC-24), which
runs the first on the laptop; the second needs the preflight record and the eval GPU, so only
this script on Kaggle runs it. Only seal_problems, descends_from_tag and is_ancestor of the gate
are reused from common/evaluation.py: check_test_gate and site_problems there are bound to the
prereg-v1 paths. Scoring reuses sweep, eval_cases, prepare_folder, metrics_writer, source_pins and
check_rules, so the eval folder has the format of evaluate.py.
Exit 1 on a bad source run, a failed sweep or a failed proof; 2 on a guard.
"""
import argparse
import csv
import hashlib
import json
import math
import os
import subprocess
import sys
import time
import tomllib
from datetime import UTC, datetime
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cache import check_cache, sha256_file
from common.evaluation import (
    EVAL_RUN_KEYS,
    SEALED_FILES,
    GuardError,
    check_rules,
    clean_metrics,
    descends_from_tag,
    eval_cases,
    metrics_writer,
    prepare_folder,
    protocol_hash,
    seal_problems,
    source_pins,
    sweep,
)
from common.model import build_model
from common.runlog import (
    RunRecord,
    config_hash,
    dump_config,
    git_info,
    load_config,
    load_run,
    versions,
)
from common.seed import set_seed
from common.strategies import strategy_hooks
from common.training import failed_reason

EXP = Path(__file__).resolve().parent
REPO = Path(__file__).resolve().parents[2]
PREREG_V2 = "prereg-v2"  # the tag of AC-10, made by the human before seeds 43 and 44 start
HERE = "experiments/0010-complete-cost"
# AC-12, in this order; the hash depends on it, and a test pins the tuple
SEALED_V2 = (f"{HERE}/hooks.py", f"{HERE}/train.py", f"{HERE}/select.py",
             f"{HERE}/compare_v2.py", f"{HERE}/open_test.py", "experiments/common/training.py",
             f"{HERE}/check_complete_cost.py", "experiments/0003-baseline/check_baseline.py",
             "experiments/0005-strategies/e3.toml", "experiments/0003-baseline/config.toml",
             f"{HERE}/selection.json")
EVAL_CONFIG = REPO / "experiments" / "0004-missing-eval" / "config.toml"  # sealed, AC-23
RUNS = EXP / "runs.toml"
EVALS = Path("results") / "0010-complete-cost" / "evals"
COMPARE_VAL = Path("results") / "0010-complete-cost" / "compare-val"
REFERENCE_EVALS = Path("results") / "0007-confirmation" / "evals"
PREFLIGHT_V2 = "preflight-v2.json"
NEW_ARMS = ("e8", "e9", "e3x")
COMPARATORS = ("e1", "e3")
PROOF_TOLERANCE = {"dice": 1e-4, "hd95_mm": 0.01, "pred_ml": 0.1}  # AC-25
COUNTERS = ("predict_seconds", "metric_seconds", "wall_time_s")


def compare_hash_v2(repo=REPO):
    """sha256 over the bytes of SEALED_FILES, then SEALED_V2, in that order (AC-12). Raises
    FileNotFoundError before selection.json is committed; callers that check turn that into a
    listed error."""
    h = hashlib.sha256()
    for name in (*SEALED_FILES, *SEALED_V2):
        h.update((Path(repo) / name).read_bytes())
    return h.hexdigest()


def hash_v2_or_error(repo=REPO):
    """(hash, []) or (None, [why]): a missing sealed file is a listed error, never a traceback."""
    try:
        return compare_hash_v2(repo), []
    except FileNotFoundError as e:
        return None, [f"{e.filename} missing, so compare_hash_v2 cannot be computed"]


def eval_config():
    """The [eval] table the sealed config gives, as evaluate.py saves it, and its config_hash."""
    saved = {"eval": {**load_config(EVAL_CONFIG)["eval"], "quick": False}}
    return saved, config_hash(saved)


def slot_key(slot):
    return f"{slot[0]}_seed{slot[1]}"


# --- the gate (AC-23) ---------------------------------------------------------------------------

def v2_seal_problems(commit, repo=REPO):
    """git diff --quiet prereg-v2 <commit> -- SEALED_V2, asked of git, so the tree cannot fool
    it. A missing tag is said as such, not as a moved file."""
    r = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", f"refs/tags/{PREREG_V2}",
                        str(commit), "--", *SEALED_V2], capture_output=True, check=False)
    if r.returncode == 0:
        return []
    if r.returncode == 1:
        return [f"commit {commit}: a v2 sealed file differs from {PREREG_V2}"]
    return [f"cannot diff {PREREG_V2} and {commit}: is the tag missing?"]


def slot_of(run_dir, rec, runs, root):
    """(slot, errors): the (arm, seed) whose runs.toml path is this run folder. A comparator run
    is refused by name: its test eval is the prereg-v1 one, read as it is."""
    try:
        manifest = tomllib.loads(Path(runs).read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        return None, [f"cannot read {runs}: {e}"]
    here = Path(run_dir).resolve()
    for arm in (*COMPARATORS, *NEW_ARMS):
        for key, path in manifest.get(arm, {}).items():
            if path and (Path(root) / path).resolve() == here:
                if arm in COMPARATORS:
                    return None, [(f"{run_dir} is the {arm} {key} run: E1, E3, E4 and E3b "
                                   "are never opened here")]
                return (arm, int(key.removeprefix("seed"))), []
    return None, [(f"{run_dir} is not a slot path of a new arm in {runs} (give --run as "
                   "runs.toml holds it)")]


def val_compare_problems(run_id, slot, val_dir, compare_val, root):
    """The val compare record: finished, clean, under prereg-v2, of today's v2 seal, and it read
    this run's val metrics.csv as it is now."""
    folder = Path(compare_val)
    if not (folder / "run.json").is_file():
        return [f"{folder} missing: run compare_v2.py --fold val first"]
    rec = load_run(folder)
    errors = []
    if rec.get("status") != "ok":
        errors.append(f"val compare: status is {rec.get('status')!r}, not 'ok'")
    if rec.get("fold") != "val":
        errors.append(f"val compare: fold is {rec.get('fold')!r}, not 'val'")
    if rec.get("git_dirty") is not False:
        errors.append(f"val compare: git_dirty is {rec.get('git_dirty')!r}, must be False")
    if rec.get("prereg_tag") != PREREG_V2:
        errors.append(f"val compare: prereg_tag is {rec.get('prereg_tag')!r}, not {PREREG_V2!r}")
    if not descends_from_tag(rec.get("git_commit"), PREREG_V2, root):
        errors.append(f"val compare: commit {rec.get('git_commit')} does not descend from "
                      f"{PREREG_V2}")
    now, missing = hash_v2_or_error(root)
    errors += missing
    if now is not None and rec.get("compare_hash_v2") != now:
        errors.append("val compare: compare_hash_v2 differs from now, a v2 sealed file moved")
    if slot is None:
        return errors
    key = slot_key(slot)
    if rec.get("run_ids", {}).get(key) != run_id:
        return errors + [f"val compare does not list run {run_id} as {key}"]
    want = rec.get("eval_sha256", {}).get(key)
    path = Path(val_dir) / "metrics.csv"
    if not path.is_file():
        return errors + [f"{path} missing, the val compare read it"]
    if sha256_file(path) != want:
        errors.append(f"{path} changed since the val compare")
    return errors


def gate_problems(rec, run_dir, git, val_dir, protocol, config, *, root, runs, compare_val, out):
    """Every rule of the AC-23 gate that needs no test metric and no Kaggle site, as error strings.
    rec is the run's run.json, git is (commit, dirty), val_dir its val eval, out the folder the
    test eval goes to. Reads no case."""
    commit, dirty = git
    errors = []
    if dirty is not False:
        errors.append(f"git_dirty is {dirty!r}, must be False: commit first")
    if rec.get("status") != "ok":
        errors.append(f"run status is {rec.get('status')!r}, not 'ok'")
    if rec.get("quick") is not False:
        errors.append("the run is a quick run")
    if not descends_from_tag(commit, PREREG_V2, root):
        errors.append(f"commit {commit} does not descend from {PREREG_V2}")
    errors += seal_problems(commit)
    errors += v2_seal_problems(commit, root)
    slot, more = slot_of(run_dir, rec, runs, root)
    errors += more
    val_dir = Path(val_dir)
    errors += val_compare_problems(rec.get("run_id"), slot, val_dir, compare_val, root)
    test_dir = Path(out) / f"{rec.get('run_id')}-test"
    if (test_dir / "run.json").is_file() and load_run(test_dir).get("status") == "ok":
        errors.append(f"{test_dir} is finished: the one look at this run has happened")
    if not (val_dir / "run.json").is_file():
        return errors + [f"{val_dir} missing: finish the val eval first, in the same --out"]
    errors += [f"val eval: {e}" for e in check_rules(val_dir, run_dir)]
    val = load_run(val_dir)
    if val.get("protocol_hash") != protocol:
        errors.append("protocol_hash differs from the val eval's")
    if val.get("config_hash") != config:
        errors.append("config_hash differs from the val eval's: the sealed config is used")
    try:
        pins = source_pins(run_dir, rec)
    except FileNotFoundError as e:
        return errors + [f"{e.filename} missing, cannot compare it with the val eval"]
    return errors + [f"{k} differs from the val eval's" for k, v in pins.items()
                     if val.get(k) != v]


def site_problems(val_dir, commit, gpu, compare_val):
    """The rules only the Kaggle session can check: this is the preflighted commit, on the GPU of
    the val eval. Every missing file is a listed error."""
    errors = []
    path = Path(compare_val) / PREFLIGHT_V2
    if not path.is_file():
        errors.append(f"{path} missing: the preflight has not passed, or its record is not here")
    else:
        rec = json.loads(path.read_text())
        if rec.get("status") != "ok":
            errors.append(f"preflight: status is {rec.get('status')!r}, not 'ok'")
        if rec.get("git_commit") != commit:
            errors.append(f"preflight passed on {rec.get('git_commit')}, this is {commit}")
    if not (Path(val_dir) / "run.json").is_file():
        return errors + [f"{val_dir} missing: no val GPU to compare"]
    val_gpu = load_run(val_dir).get("gpu")
    if gpu != val_gpu:
        errors.append(f"gpu is {gpu!r}, the val eval used {val_gpu!r}: run it in a T4 session")
    return errors


def mode_problems(a, root):
    """Which flags go with which fold. A proof never writes under results/, so it cannot rename
    a sealed eval aside with --rerun-reason."""
    errors = []
    if a.fold == "test":
        if not a.open_test:
            errors.append("--open-test not given")
        if a.proof:
            errors.append("--proof is only for --fold val")
        if a.rerun_reason:
            errors.append("--rerun-reason is not allowed on test: a finished look stays")
    else:
        if a.open_test:
            errors.append("--open-test is only for --fold test")
        if not a.proof:
            errors.append("a val eval of a new arm uses 0004-missing-eval/evaluate.py; this "
                           "script runs val only with --proof")
        results = (Path(root) / "results").resolve()
        if Path(a.out).resolve().is_relative_to(results):
            errors.append(f"--out {a.out} is under {results}: a proof goes to a scratch folder")
    return errors


# --- the proof (AC-25) --------------------------------------------------------------------------

def _value(text):
    return float(text) if text not in ("", None) else math.nan


def _close(a, b, tol):
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    if math.isinf(a) or math.isinf(b):
        return a == b
    return abs(a - b) <= tol


def proof_problems(proof_dir, reference_dir):
    """Every row of the proof eval against the reference eval: the same (case, pattern, region)
    keys, and Dice, HD95 and pred_ml within PROOF_TOLERANCE. Returns error strings."""
    rows = {}
    for name, d in (("proof", proof_dir), ("reference", reference_dir)):
        path = Path(d) / "metrics.csv"
        if not path.is_file():
            return [f"{name}: {path} missing"]
        if load_run(d).get("status") != "ok":
            return [f"{name}: {d} is not finished"]
        with open(path, newline="") as f:
            rows[name] = {(r["case"], r["pattern_id"], r["region"]): r for r in csv.DictReader(f)}
    proof, ref = rows["proof"], rows["reference"]
    if set(proof) != set(ref):
        return [(f"row keys differ: {len(set(ref) - set(proof))} missing, "
                 f"{len(set(proof) - set(ref))} extra")]
    errors = []
    for column, tol in PROOF_TOLERANCE.items():
        far = [k for k in sorted(ref)
               if not _close(_value(proof[k][column]), _value(ref[k][column]), tol)]
        if far:
            errors.append(f"{column}: {len(far)} row(s) differ by over {tol}, first {far[0]}")
    return errors


# --- scoring, as evaluate.py ---------------------------------------------------------------------

def progress_recorder(run, device):
    """A sweep progress callback, as evaluate.py: run.json holds the totals after every pair."""
    base = {k: run.data[k] for k in COUNTERS}
    peak = run.data["peak_vram_reserved_mib"]
    start = time.time()
    stop_after = int(os.environ.get("EVAL_STOP_AFTER", "0"))
    pairs = 0

    def record(seconds):
        nonlocal pairs, peak
        if device.type == "cuda":
            peak = max(peak or 0.0, torch.cuda.max_memory_reserved() / 2**20)
        run.update(predict_seconds=base["predict_seconds"] + seconds["predict_seconds"],
                   metric_seconds=base["metric_seconds"] + seconds["metric_seconds"],
                   wall_time_s=base["wall_time_s"] + time.time() - start,
                   peak_vram_reserved_mib=peak)
        run.write()
        pairs += 1
        if pairs == stop_after:
            raise SystemExit(3)

    return record


def score(a, rec, saved, device, gpu, commit, dirty, protocol):
    """The body of evaluate.py from the source run checks on. Returns (exit code, eval folder)."""
    if rec["status"] != "ok":
        print(f"ERROR: run status is {rec['status']!r}, not 'ok'; nothing evaluated")
        return 1, None
    best = a.run / "checkpoints" / "best.pt"
    if not best.is_file():
        print(f"ERROR: {best} missing")
        return 1, None
    state = torch.load(best, map_location="cpu")
    if state["config_hash"] != rec["config_hash"]:
        print(f"ERROR: best.pt config hash {state['config_hash']} differs from run.json "
              f"{rec['config_hash']}; nothing evaluated")
        return 1, None
    eval_cfg = saved["eval"]
    cfg = load_config(a.run / "config.toml")
    try:
        cases = eval_cases(cfg, eval_cfg, rec, a.fold)
    except GuardError as e:
        print(f"ERROR: {e}; nothing evaluated")
        return 2, None
    errors = check_cache(cfg, cases, allowed_folds=(a.fold,))
    if errors:
        print("ERROR: cache guard, nothing evaluated:\n" + "\n".join("  " + e for e in errors[:20]))
        return 2, None

    eval_id = f"{rec['run_id']}-{a.fold}"
    eval_dir = a.out / eval_id
    fields = {
        "eval_id": eval_id, "quick": False, "fold": a.fold, "n_cases": len(cases),
        "source_run": str(a.run), "source_run_id": rec["run_id"],
        "source_config_hash": rec["config_hash"], "source_seed": rec["seed"],
        "protocol_hash": protocol, **source_pins(a.run, rec),
        "config_hash": config_hash(saved), "git_commit": commit, "git_dirty": dirty,
        "seed": eval_cfg["seed"], "device": device.type, "versions": versions(), "gpu": gpu}
    reason = (a.rerun_reason or "").strip()
    metrics = eval_dir / "metrics.csv"
    try:
        old, superseded = prepare_folder(eval_dir, fields, reason)
        done = clean_metrics(metrics) if old is not None else set()
    except GuardError as e:
        print(f"ERROR: {e}; nothing evaluated")
        return 2, None

    eval_dir.mkdir(parents=True, exist_ok=True)
    if old is not None:
        run = RunRecord(
            eval_dir, keys=EVAL_RUN_KEYS, defaults={k: v for k, v in old.items() if k != "status"},
            reason=None, resumes=old["resumes"] + [{
                "utc": datetime.now(UTC).isoformat(timespec="seconds"), "done_pairs": len(done),
                "git_commit": commit, "previous_status": old["status"]}])
        print(f"{eval_id}: resuming, {len(done)} pairs done")
    else:
        dump_config(saved, eval_dir / "config.toml")
        run = RunRecord(
            eval_dir, keys=EVAL_RUN_KEYS,
            defaults={"resumes": [], **dict.fromkeys(COUNTERS, 0.0)},
            rerun_reason=reason or None, superseded=superseded, **fields)
    print(f"{eval_id}: {len(cases)} cases, config {fields['config_hash'][:12]}, git {commit}")

    try:
        set_seed(eval_cfg["seed"])
        model = build_model(cfg).to(device)
        model.load_state_dict(state["model"])
        model.eval()
        with open(metrics, "a", newline="") as f:
            sweep(model, cases, cfg, device, metrics_writer(f, eval_id), done=done,
                  image_hook=strategy_hooks(cfg)["image_hook"],
                  progress=progress_recorder(run, device))
    except Exception as e:  # noqa: BLE001 (any failure must end as status failed)
        run.update(status="failed", reason=failed_reason(e))
        run.write()
        print(f"ERROR: sweep failed: {failed_reason(e)}")
        return 1, eval_dir
    run.update(status="ok")
    run.write()
    print(f"{len(cases)} cases x 15 patterns x 3 regions -> {metrics}")
    return 0, eval_dir


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--run", required=True, type=Path)
    ap.add_argument("--fold", required=True, choices=["val", "test"])
    ap.add_argument("--out", type=Path, help=f"default {EVALS} on test; a scratch folder on val")
    ap.add_argument("--runs", type=Path, default=RUNS)
    ap.add_argument("--root", type=Path, default=REPO, help="the folder that holds results/")
    ap.add_argument("--reference", type=Path,
                    help=f"proof only; default {REFERENCE_EVALS}/<run id>-val under --root")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--open-test", action="store_true")
    ap.add_argument("--proof", action="store_true")
    ap.add_argument("--rerun-reason", default="")
    a = ap.parse_args(argv)
    if a.out is None:
        if a.fold == "val":
            print("ERROR: --proof needs --out <scratch folder>")
            return 2
        a.out = a.root / EVALS

    # first, before the run record, any case list, cache file or weight (AC-23)
    errors = mode_problems(a, a.root)
    if errors:
        head = "test gate, nothing read" if a.fold == "test" else "proof refused, nothing read"
        print(f"ERROR: {head}:\n" + "\n".join("  " + e for e in errors))
        return 2
    rec = load_run(a.run)
    commit, dirty = git_info()
    protocol = protocol_hash()
    saved, config = eval_config()
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu")
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else None
    val_dir = a.out / f"{rec['run_id']}-val"
    compare_val = a.root / COMPARE_VAL
    if a.fold == "test":
        errors = gate_problems(rec, a.run, (commit, dirty), val_dir, protocol, config,
                               root=a.root, runs=a.runs, compare_val=compare_val, out=a.out)
        errors += site_problems(val_dir, commit, gpu, compare_val)
        if errors:
            print("ERROR: test gate, nothing read:\n" + "\n".join("  " + e for e in errors))
            return 2

    code, eval_dir = score(a, rec, saved, device, gpu, commit, dirty, protocol)
    if code or not a.proof:
        return code
    reference = a.reference or a.root / REFERENCE_EVALS / f"{rec['run_id']}-val"
    errors = proof_problems(eval_dir, reference)
    if errors:
        print("ERROR: proof FAILED against " + str(reference) + ":\n"
              + "\n".join("  " + e for e in errors))
        return 1
    print(f"proof PASS: every row of {eval_dir} matches {reference} (AC-25 tolerances)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
