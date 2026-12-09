"""The check of the complete input cost runs (spec 0009, AC-5, AC-6, AC-13).

    uv run python experiments/0010-complete-cost/check_complete_cost.py --runs \
        experiments/0010-complete-cost/runs.toml
Exit 1, printing every failure, unless runs.toml is well formed and every filled slot of [e8],
[e9] and [e3x] holds a sound run. The manifest: no unknown table or entry, every path under
results/, no run id in two slots, [e1] and [e3] equal to experiments/0007-confirmation/runs.toml,
[replaced] written as `<run id> = "<arm> seed<N>: <reason>"` with at most 2 per slot. Each filled
new slot: run.json status ok and not quick; its seed and its config seed equal the slot; iterations
equal the config and the val history has iterations / val_every points; metrics_val.csv exists
(from 0003-baseline/evaluate.py); source.json names the run that the confirmation manifest holds
for the source arm (e1 for E8, e3 for E9 and E3x) and seed, and its best_sha256 equals that best.pt
now; the saved config, seed removed, is its base with exactly the AC-1 changes; best_score is at
least BEST_SCORE_MIN of check_baseline.py; and no prereg-v1 sealed file differs at the run's
commit. Empty slots are skipped, but at least one must be filled. Reads run files and git only, so
it needs no GPU and reads no eval and no test case.
"""
import argparse
import copy
import importlib.util
import json
import subprocess
import sys
import tomllib
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cache import sha256_file
from common.evaluation import PREREG_TAG, SEALED_FILES
from common.runlog import load_config, load_run

REPO = Path(__file__).resolve().parents[2]
EXPERIMENTS = REPO / "experiments"
CONFIRM_RUNS = EXPERIMENTS / "0007-confirmation" / "runs.toml"
COMPARATORS = ("e1", "e3")
NEW_ARMS = ("e8", "e9", "e3x")
SEEDS = (42, 43, 44)
SOURCE = {"e8": ("teacher", "e1"), "e9": ("init", "e3"), "e3x": ("init", "e3")}  # AC-4
MAX_REPEATS = 2  # AC-6, per slot
# the AC-1 changes, written out here so a drifted toml fails too
FINETUNE_TRAIN = {"iterations": 8000, "val_every": 1000, "warmup": 200, "lr": 1e-4}


def label(arm, seed):
    return f"{arm} seed{seed}"


def without(cfg, key):
    return {k: v for k, v in cfg.items() if k != key}


def best_score_min():
    """BEST_SCORE_MIN of 0003-baseline/check_baseline.py, loaded from its own file."""
    path = EXPERIMENTS / "0003-baseline" / "check_baseline.py"
    spec = importlib.util.spec_from_file_location("complete_cost_0010_check_baseline", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod.BEST_SCORE_MIN


def expected_config(arm):
    """The config of an arm as AC-1 defines it, from its base file plus exactly its changes."""
    if arm == "e8":
        cfg = load_config(EXPERIMENTS / "0005-strategies" / "e3.toml")
        cfg["distill"] = {"teacher": "e1", "alpha": 0.5}
        return cfg
    cfg = copy.deepcopy(load_config(EXPERIMENTS / "0003-baseline" / "config.toml"))
    cfg["train"].update(FINETUNE_TRAIN)
    cfg["finetune"] = {"init": "e3"}
    if arm == "e3x":
        cfg["strategy"] = {"name": "dropout"}
    return cfg


def config_problems(arm, cfg):
    """AC-1 on a saved config: its base with exactly the AC-1 changes, seed aside."""
    return [] if without(cfg, "seed") == without(expected_config(arm), "seed") else [
        "config differs from its base plus the AC-1 changes"]


def read_toml(path):
    try:
        return tomllib.loads(Path(path).read_text()), []
    except (OSError, tomllib.TOMLDecodeError) as e:
        return None, [f"cannot read {path}: {e}"]


def manifest_problems(path, root, confirm=CONFIRM_RUNS):
    """Every failed manifest rule. Returns (errors, {(arm, seed): run folder}) over the filled
    slots of every arm, the comparators included."""
    manifest, errors = read_toml(path)
    if errors:
        return errors, {}
    confirmed, more = read_toml(confirm)
    if more:
        return more, {}
    arms = (*COMPARATORS, *NEW_ARMS)
    errors = [f"manifest: unknown table [{k}]" for k in manifest if k not in (*arms, "replaced")]
    dirs = {}
    for arm in arms:
        table = manifest.get(arm, {})
        if not isinstance(table, dict):
            errors.append(f"manifest: [{arm}] is not a table")
            continue
        errors += [f"manifest: unknown entry {arm}.{k}" for k in table
                   if k not in {f"seed{s}" for s in SEEDS}]
        for seed in SEEDS:
            value = table.get(f"seed{seed}", "")
            if not isinstance(value, str):
                errors.append(f"manifest: {label(arm, seed)} is not a path")
            elif value and (Path(value).parts[0] != "results" or ".." in Path(value).parts):
                errors.append(f"manifest: {label(arm, seed)} is not under results/: {value}")
            elif value:
                dirs[arm, seed] = Path(root) / value
    for arm in COMPARATORS:
        if manifest.get(arm) != confirmed.get(arm):
            errors.append(f"manifest: [{arm}] differs from {confirm.name} of 0007-confirmation")
    ids = Counter(folder.name for folder in dirs.values())
    errors += [f"manifest: run id {run} is in {n} slots" for run, n in ids.items() if n > 1]
    return errors, dirs


def replaced_problems(path, dirs):
    """AC-6: each entry of [replaced] is `<run id> = "<arm> seed<N>: <reason>"` for a new arm,
    its run is out of every slot, and a slot has at most MAX_REPEATS."""
    replaced = (read_toml(path)[0] or {}).get("replaced", {})
    names = {label(arm, seed) for arm in NEW_ARMS for seed in SEEDS}
    in_use = {folder.name for folder in dirs.values()}
    errors = [f"[replaced] {run}: it is still in a slot" for run in replaced if run in in_use]
    slots = Counter()
    for run, entry in replaced.items():
        name, _, reason = str(entry).partition(":")
        if name not in names or not reason.strip():
            errors.append(f'[replaced] {run}: write it as "<arm> seed<N>: <reason>"')
        slots[name] += 1
    return errors + [f"{name}: {n} repeats, the limit is {MAX_REPEATS}"
                     for name, n in slots.items() if n > MAX_REPEATS]


def source_problems(arm, seed, run_dir, root, confirm=CONFIRM_RUNS):
    """AC-4 and AC-5: source.json names the confirmation run of the source arm and seed, and its
    best_sha256 is that best.pt now."""
    path = Path(run_dir) / "source.json"
    if not path.is_file():
        return ["source.json missing"]
    saved = json.loads(path.read_text())
    role, source_arm = SOURCE[arm]
    want_path = (read_toml(confirm)[0] or {}).get(source_arm, {}).get(f"seed{seed}", "")
    if not want_path:
        return [f"{confirm.name} has no {label(source_arm, seed)}"]
    source = Path(root) / want_path
    errors = [f"source.json {k} is {saved.get(k)!r}, expected {v!r}"
              for k, v in (("arm", source_arm), ("role", role), ("run_path", want_path))
              if saved.get(k) != v]
    if not (source / "run.json").is_file():
        return errors + [f"{want_path} has no run.json"]
    if saved.get("run_id") != load_run(source)["run_id"]:
        errors.append(f"source.json run_id is {saved.get('run_id')!r}, {want_path} holds "
                      f"{load_run(source)['run_id']!r}")
    best = source / "checkpoints" / "best.pt"
    if not best.is_file():
        errors.append(f"{want_path} has no checkpoints/best.pt")
    elif saved.get("best_sha256") != sha256_file(best):
        errors.append(f"source.json best_sha256 does not match {want_path} best.pt now")
    return errors


def sealed_problems(commit, repo=REPO):
    """AC-5 and AC-11: no prereg-v1 sealed file differs at the run's commit. An unknown commit or
    tag fails too, because git then exits 128."""
    diff = subprocess.run(["git", "-C", str(repo), "diff", "--quiet", f"refs/tags/{PREREG_TAG}",
                           str(commit), "--", *SEALED_FILES], capture_output=True, check=False)
    return [f"commit {commit}: a sealed file differs from {PREREG_TAG}, or git cannot tell"] \
        if diff.returncode else []


def run_problems(arm, seed, run_dir, root, floor, confirm=CONFIRM_RUNS):
    """Every failed AC-5 rule of one filled new slot."""
    run_dir = Path(run_dir)
    missing = [f"{name} missing" for name in ("run.json", "config.toml")
               if not (run_dir / name).is_file()]
    if missing:
        return missing
    rec, cfg = load_run(run_dir), load_config(run_dir / "config.toml")
    errors = []
    if rec.get("status") != "ok":
        errors.append(f"status is {rec.get('status')!r}, not 'ok'")
    if rec.get("quick") is not False:
        errors.append("a quick run")
    if rec.get("seed") != seed or cfg.get("seed") != seed:
        errors.append(f"seed is {rec.get('seed')!r}, config seed is {cfg.get('seed')!r}, "
                      f"slot says {seed}")
    t = cfg.get("train", {})
    if rec.get("iterations") != t.get("iterations"):
        errors.append(f"{rec.get('iterations')} iterations, the config says {t.get('iterations')}")
    points = len(rec.get("val_history") or [])
    if not t.get("val_every") or points * t["val_every"] != t.get("iterations"):
        errors.append(f"{points} val points, expected iterations / val_every")
    if not (run_dir / "metrics_val.csv").is_file():
        errors.append("metrics_val.csv missing (run 0003-baseline/evaluate.py --run on it)")
    errors += source_problems(arm, seed, run_dir, root, confirm)
    errors += config_problems(arm, cfg)
    score = rec.get("best_score")
    if not isinstance(score, int | float) or score < floor:
        errors.append(f"best_score {score!r} is below BEST_SCORE_MIN {floor}")
    errors += sealed_problems(rec.get("git_commit"))
    return errors


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--root", type=Path, default=REPO, help="the folder that holds results/")
    ap.add_argument("--confirm-runs", type=Path, default=CONFIRM_RUNS,
                    help="the confirmation manifest that names the source runs")
    a = ap.parse_args(argv)
    errors, dirs = manifest_problems(a.runs, a.root, a.confirm_runs)
    errors += replaced_problems(a.runs, dirs)
    new = {slot: d for slot, d in dirs.items() if slot[0] in NEW_ARMS}
    if not new and not errors:
        errors += [f"{label(arm, 42)}: empty, the pilot slot" for arm in NEW_ARMS]
        errors.append("no filled slot of e8, e9 or e3x to check")
    floor = best_score_min()
    for (arm, seed), run_dir in sorted(new.items()):
        found = run_problems(arm, seed, run_dir, a.root, floor, a.confirm_runs)
        print(f"{label(arm, seed)}: {'FAIL' if found else 'ok'} ({run_dir.name})")
        errors += [f"{label(arm, seed)}: {e}" for e in found]
    for e in errors:
        print(f"FAIL: {e}")
    if errors:
        return 1
    print(f"PASS: {len(new)} run(s) checked, manifest sound, no sealed file moved")
    return 0


if __name__ == "__main__":
    sys.exit(main())
