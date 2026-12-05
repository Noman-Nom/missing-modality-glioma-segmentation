"""E8, E9 and E3x training (spec 0009): E1 settings, a teacher or start model from the confirmation runs.

A copy of experiments/0003-baseline/train.py, changed only as spec 0009, AC-4 says. Run from the
repo root, after the 0003-baseline preprocess.py:
    uv run python experiments/0010-complete-cost/train.py --config experiments/0010-complete-cost/e8.toml
    uv run python experiments/0010-complete-cost/train.py --config <e9|e3x>.toml --seed 43
    uv run python experiments/0010-complete-cost/train.py --config <...>.toml --quick   # fast gate
    uv run python experiments/0010-complete-cost/train.py --resume <run dir>   # after a failure
The arm comes from the config: [distill] is E8 (teacher: the E1 best.pt of the same seed, frozen),
[finetune] is E9, or E3x when it also has [strategy] name = "dropout" (start weights: the E3
best.pt of the same seed). The source run is looked up in experiments/0007-confirmation/runs.toml
by arm and seed, and must exist, be status ok and not quick, and have the same seed. Its id, path
and best.pt sha256 go into source.json in the run folder before the first step; a resume checks
the file again and refuses a missing file or any mismatch. Writes results/0010-complete-cost/runs/
<run_id>/ in the E1 run folder format. Never reads the test fold. Exit 0 ok, 1 failed, 2 bad
config, inputs, cache guard, source or resume refused (before training), 130 Ctrl+C.
"""
import argparse
import copy
import json
import os
import sys
import tomllib
from datetime import UTC, datetime
from functools import partial
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
from common.cache import (
    cache_dir,
    check_cache,
    preprocess_hash,
    read_cache_json,
    repo_path,
    sha256_file,
)
from common.data import fold_cases
from common.model import build_model
from common.runlog import config_hash, load_config, load_run
from common.strategies import keep_image, strategy_hooks, strategy_name
from common.training import RUN_KEYS, check_config, make_run_dir, train
from hooks import distill_hook

REPO = HERE.parents[1]
CONFIRM_RUNS = REPO / "experiments" / "0007-confirmation" / "runs.toml"
SOURCE_KEYS = ("arm", "role", "run_id", "run_path", "best_sha256")
QUICK = {"train": {"iterations": 10, "val_every": 5, "warmup": 2, "patch": [64, 64, 64],
                   "num_workers": 0},
         "infer": {"roi": [64, 64, 64]}}
QUICK_TRAIN, QUICK_VAL = 2, 1


def apply_quick(cfg):
    cfg = copy.deepcopy(cfg)
    for section, values in QUICK.items():
        cfg[section].update(values)
    return cfg


def effective_config(path, quick=False, seed=None):
    """The config after --quick and --seed, before hashing."""
    cfg = load_config(path)
    if quick:
        cfg = apply_quick(cfg)
    if seed is not None:
        cfg["seed"] = seed
    return cfg


def run_cases(cfg, quick=False):
    """(train, val) case IDs of the config: fold_cases() filtered, the first few when quick."""
    d = cfg["data"]
    splits = repo_path(d["splits_csv"])
    train_cases = fold_cases(splits, "train", d["train_timepoints"], d["exclude_flair_flag"])
    val_cases = fold_cases(splits, "val", d["val_timepoints"], d["exclude_flair_flag"])
    if quick:
        train_cases, val_cases = train_cases[:QUICK_TRAIN], val_cases[:QUICK_VAL]
    return train_cases, val_cases


def arm_of(cfg):
    """"e8", "e9" or "e3x" from the config's sections, or None for a config of no arm here."""
    if "distill" in cfg and "finetune" not in cfg:
        return "e8"
    if "finetune" in cfg and "distill" not in cfg:
        return "e3x" if strategy_name(cfg) == "dropout" else "e9"
    return None


def arm_problems(cfg):
    """Problems of the arm sections that must stop a run (exit 2), as strings; empty = fine."""
    arm = arm_of(cfg)
    if arm is None:
        return ["the config needs exactly one of [distill] (E8) or [finetune] (E9, E3x)"]
    if arm == "e8":
        d = cfg["distill"]
        problems = [] if set(d) == {"teacher", "alpha"} else \
            [f"[distill] must hold teacher and alpha only, got {sorted(d)}"]
        a = d.get("alpha")
        if isinstance(a, bool) or not isinstance(a, int | float) or not 0 <= a <= 1:
            problems.append(f"[distill] alpha must be a number from 0 to 1, got {a!r}")
        if strategy_name(cfg) != "dropout":
            problems.append("E8 needs [strategy] name = \"dropout\", the drops of E3")
        return problems
    f = cfg["finetune"]
    problems = [] if set(f) == {"init"} else [f"[finetune] must hold init only, got {sorted(f)}"]
    if strategy_name(cfg) not in (None, "dropout"):
        problems.append("[finetune] runs only with no [strategy] (E9) or dropout (E3x)")
    return problems


def source_of(cfg):
    """(role, source arm): ("teacher", [distill] teacher) for E8, ("init", [finetune] init) else."""
    if arm_of(cfg) == "e8":
        return "teacher", cfg["distill"]["teacher"]
    return "init", cfg["finetune"]["init"]


def resolve_source(cfg, manifest=None):
    """The source run of the config's arm and seed from the confirmation manifest (AC-4).
    Returns (source dict with SOURCE_KEYS, problems); the dict is None when any problem holds."""
    role, arm = source_of(cfg)
    seed = cfg["seed"]
    manifest = Path(manifest or CONFIRM_RUNS)
    try:
        runs = tomllib.loads(manifest.read_text())
    except (OSError, tomllib.TOMLDecodeError) as e:
        return None, [f"cannot read the manifest {manifest}: {e}"]
    path = runs.get(arm, {}).get(f"seed{seed}", "")
    if not path:
        return None, [f"{manifest.name} has no {arm} run for seed {seed}"]
    run_dir = repo_path(path)
    if not (run_dir / "run.json").is_file():
        return None, [f"the {arm} seed {seed} run {path} has no run.json"]
    rec = load_run(run_dir)
    problems = []
    if rec.get("status") != "ok":
        problems.append(f"the {arm} seed {seed} run {path} is not ok (status {rec.get('status')})")
    if rec.get("quick"):
        problems.append(f"the {arm} seed {seed} run {path} is a quick run")
    if rec.get("seed") != seed:
        problems.append(f"the {arm} run {path} has seed {rec.get('seed')}, not {seed}")
    best = run_dir / "checkpoints" / "best.pt"
    if not best.is_file():
        problems.append(f"the {arm} seed {seed} run {path} has no checkpoints/best.pt")
    if problems:
        return None, problems
    return {"arm": arm, "role": role, "run_id": rec["run_id"], "run_path": path,
            "best_sha256": sha256_file(best)}, []


def write_source(run_dir, source):
    (Path(run_dir) / "source.json").write_text(json.dumps(source, indent=2) + "\n")


def source_json_problems(run_dir, cfg, manifest=None):
    """Why a resume must refuse this run's source.json (AC-4), as strings; empty = it matches."""
    path = Path(run_dir) / "source.json"
    if not path.is_file():
        return ["source.json is missing; the source of the start or teacher model is unknown"]
    saved = json.loads(path.read_text())
    source, problems = resolve_source(cfg, manifest)
    if problems:
        return problems
    return [f"source.json {k} is {saved.get(k)!r}, the manifest now gives {source[k]!r}"
            for k in SOURCE_KEYS if saved.get(k) != source[k]]


def load_source_model(source):
    """(model on the CPU, state dict) of the source run's best.pt, built from its own config."""
    run_dir = repo_path(source["run_path"])
    model = build_model(load_config(run_dir / "config.toml"))
    state = torch.load(run_dir / "checkpoints" / "best.pt", map_location="cpu")["model"]
    model.load_state_dict(state)
    return model, state


def run_hooks(cfg, source, device, resume=False):
    """The train() keywords of the arm: E8 the bound distill hook, E9 keep_batch and E3x
    dropout_hook with the start weights (a resume takes them from last.pt instead)."""
    model, state = load_source_model(source)
    if arm_of(cfg) == "e8":
        teacher = model.to(device).eval().requires_grad_(False)
        return {"batch_hook": partial(distill_hook, teacher=teacher,
                                      alpha=cfg["distill"]["alpha"]),
                "image_hook": keep_image}
    return {**strategy_hooks(cfg), "init_state": None if resume else state}


def pid_alive(path):
    """True when train.pid names a process that is still running."""
    try:
        pid = int(Path(path).read_text())
    except (OSError, ValueError):
        return False
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    return True


def resume_problems(run_dir):
    """Why --resume must refuse this run (spec 0003 AC-11, spec 0009 AC-4), as strings; empty =
    it may continue. Returns (problems, config, run.json)."""
    run_dir = Path(run_dir)
    if not (run_dir / "run.json").is_file() or not (run_dir / "config.toml").is_file():
        return [f"{run_dir} has no run.json or config.toml"], None, None
    rec, cfg = load_run(run_dir), load_config(run_dir / "config.toml")
    if set(rec) != set(RUN_KEYS):
        return [f"run.json keys are not the E1 keys: {sorted(set(rec) ^ set(RUN_KEYS))}"], cfg, rec
    if rec["status"] == "ok":
        return ["the run finished (status ok); start a new run instead"], cfg, rec
    if rec["status"] == "running" and pid_alive(run_dir / "train.pid"):
        return ["the run is still training (process in train.pid is alive)"], cfg, rec
    problems = []
    if config_hash(cfg) != rec["config_hash"]:
        problems.append("the run's config.toml was changed (hash differs from run.json)")
    problems += check_config(cfg)
    problems += arm_problems(cfg)
    if not problems:
        problems += source_json_problems(run_dir, cfg)
    info = read_cache_json(cache_dir(cfg))
    if preprocess_hash(cfg) != rec["cache_hash"] or (info and info["preprocess_hash"]
                                                     != rec["cache_hash"]):
        problems.append("the cache hash differs from run.json cache_hash")
    if not (run_dir / "checkpoints" / "last.pt").is_file():
        problems.append("no last.pt (it failed before the first val point); start a new run")
    problems += check_cache(cfg, rec["train_cases"] + rec["val_cases"])
    return problems, cfg, rec


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=None, help="e8.toml, e9.toml or e3x.toml")
    ap.add_argument("--seed", type=int, default=None, help="overrides seed before hashing")
    ap.add_argument("--out", default=None, help="default: results/0010-complete-cost/runs")
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--resume", type=Path, default=None, metavar="RUN_DIR")
    a = ap.parse_args(argv)
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu")

    if a.resume:
        if a.config or a.seed is not None or a.out or a.quick:
            print("ERROR: --resume takes only --device; the run's own config.toml is used")
            return 2
        problems, cfg, rec = resume_problems(a.resume)
        if problems:
            print("ERROR: resume refused, nothing trained:\n"
                  + "\n".join("  " + p for p in problems[:20]))
            return 2
        source = json.loads((Path(a.resume) / "source.json").read_text())
        return train(cfg, a.resume, rec["run_id"], rec["train_cases"], rec["val_cases"],
                     device=device, quick=rec["quick"], resume=True,
                     **run_hooks(cfg, source, device, resume=True))

    if not a.config:
        print("ERROR: --config is required (e8.toml, e9.toml or e3x.toml)")
        return 2
    cfg = effective_config(a.config, a.quick, a.seed)
    bad = check_config(cfg) + arm_problems(cfg)
    if bad:
        print("ERROR: bad config, nothing trained:\n" + "\n".join("  " + e for e in bad))
        return 2
    source, problems = resolve_source(cfg)
    if problems:
        print("ERROR: source run refused, nothing trained:\n"
              + "\n".join("  " + p for p in problems[:20]))
        return 2
    train_cases, val_cases = run_cases(cfg, a.quick)
    errors = check_cache(cfg, train_cases + val_cases)
    if errors:
        print(f"ERROR: cache guard, nothing trained ({len(errors)} problem(s)):")
        print("\n".join("  " + e for e in errors[:20]))
        return 2

    hooks = run_hooks(cfg, source, device)
    run_id, run_dir = make_run_dir(a.out or REPO / "results" / "0010-complete-cost" / "runs",
                                   f"{datetime.now(UTC):%Y%m%d-%H%M%S}-{config_hash(cfg)[:8]}")
    write_source(run_dir, source)
    print(f"{arm_of(cfg)}: {source['role']} {source['arm']} seed {cfg['seed']} run "
          f"{source['run_id']} (best.pt sha256 {source['best_sha256'][:12]})")
    return train(cfg, run_dir, run_id, train_cases, val_cases, device=device, quick=a.quick,
                 **hooks)


if __name__ == "__main__":
    sys.exit(main())
