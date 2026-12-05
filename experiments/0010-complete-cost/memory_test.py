"""E8 GPU memory and speed measure (spec 0009, AC-28): the full e8.toml with its frozen teacher.

    uv run python experiments/0010-complete-cost/memory_test.py    # human, on the Kaggle T4
Before the pilot, in one process, through the same Trainer and distill_hook that train.py binds:
the teacher is the E1 best.pt of the config seed, resolved and loaded as train.py does it, then
[memory_test] steps training steps on the train fold, then a val phase on the 2 largest val cases
with the teacher still in memory. Records peak VRAM (allocated and reserved,
the teacher's weights included), seconds per iteration over the steps after SKIP_STEPS, data wait
per step, val seconds per case, and the projected training plus val hours of the full run, which you copy into KAGGLE.md. It is a
measure, not a gate: no laptop limit applies to full runs (ADR 0002), so it fails only on OOM or
with no GPU. Writes results/0010-complete-cost/memory_test.json. Never reads the test fold.
Exit 0 measured, 1 OOM or no GPU (a CPU run never passes), 2 bad config, source or cache guard.
"""
import argparse
import importlib.util
import json
import math
import statistics
import sys
import time
from pathlib import Path

import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
from common.cache import cache_dir, check_cache, read_manifest
from common.runlog import config_hash
from common.seed import set_seed
from common.training import SELECTION_PATTERN, Trainer, check_config, validate

REPO = HERE.parents[1]
SKIP_STEPS = 50  # warm up: s/iter is the mean over the steps after these
N_VAL_CASES = 2  # val runs on the largest cases, with the teacher still in memory, as 0003 does
KEYS = ("peak_vram_allocated_mib", "peak_vram_reserved_mib", "seconds_per_iteration",
        "data_wait_s_per_step", "steps", "val_cases", "val_seconds", "projected_train_hours", "teacher_run_id", "gpu",
        "config_hash", "measured", "failure")


def sibling(name):
    """A script of this experiment, loaded from its own file under its own module name."""
    spec = importlib.util.spec_from_file_location(f"complete_cost_0010_{name}", HERE / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def largest_val_cases(cfg, val_cases, n=N_VAL_CASES):
    """The n val cases with the most cropped voxels in manifest.csv, ties by sorted case ID (a
    copy of 0003-baseline/memory_test.py, since experiments share code only through common/)."""
    manifest = read_manifest(cache_dir(cfg))
    size = lambda c: math.prod(int(manifest[c][k]) for k in ("shape_d", "shape_h", "shape_w"))
    return sorted(sorted(val_cases), key=size, reverse=True)[:n]


def projected_hours(s_per_it, val_seconds, n_val, t):
    """Training plus val time of the full run; val uses the largest cases, so it overestimates."""
    return (s_per_it * t["iterations"]
            + val_seconds * n_val * t["iterations"] / t["val_every"]) / 3600


cc = sibling("train")  # resolve_source, run_hooks and run_cases, exactly as train.py runs them


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default=HERE / "e8.toml")
    ap.add_argument("--device", choices=["auto", "cpu"], default="auto")
    ap.add_argument("--out", default=REPO / "results" / "0010-complete-cost")
    a = ap.parse_args(argv)

    cfg = cc.effective_config(a.config)
    bad = check_config(cfg) + cc.arm_problems(cfg)
    if not bad and cc.arm_of(cfg) != "e8":
        bad = ["the measure is for E8, the one arm with a teacher"]
    if bad:
        print("ERROR: bad config:\n" + "\n".join("  " + e for e in bad))
        return 2
    source, problems = cc.resolve_source(cfg)
    if problems:
        print("ERROR: source run refused, nothing run:\n" + "\n".join("  " + p for p in problems))
        return 2
    train_cases, val_cases = cc.run_cases(cfg)
    errors = check_cache(cfg, train_cases + val_cases)
    if errors:
        print(f"ERROR: cache guard, nothing run ({len(errors)} problem(s)):")
        print("\n".join("  " + e for e in errors[:20]))
        return 2
    device = torch.device("cuda" if a.device == "auto" and torch.cuda.is_available() else "cpu")
    n = cfg["memory_test"]["steps"]
    print(f"E8 measure: {n} steps, teacher {source['run_id']}, device {device.type}, "
          f"config hash {config_hash(cfg)[:12]}")

    gen = set_seed(cfg["seed"])
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats()  # before the teacher moves, so its weights count
    val_big = largest_val_cases(cfg, val_cases)
    steps, val_times, failure = [], [], None
    try:
        hook = cc.run_hooks(cfg, source, device)["batch_hook"]
        tr = Trainer(cfg, device, train_cases, gen)
        steps = [tr.step(i, batch_hook=hook) for i in range(1, n + 1)]
        for c in val_big:
            v0 = time.time()
            validate(tr.model, [c], (SELECTION_PATTERN,), cfg, device)
            val_times.append(time.time() - v0)
    except torch.cuda.OutOfMemoryError as e:
        failure = f"CUDA out of memory: {str(e).splitlines()[0]}"

    timed = steps[SKIP_STEPS:] if len(steps) > SKIP_STEPS else steps
    s_it = statistics.mean(s["seconds"] for s in timed) if timed else None
    wait = statistics.mean(s["data_wait"] for s in timed) if timed else None
    peaks = ((torch.cuda.max_memory_allocated() / 2**20, torch.cuda.max_memory_reserved() / 2**20)
             if device.type == "cuda" else (None, None))
    val_s = statistics.mean(val_times) if val_times else None
    hours = (projected_hours(s_it, val_s, len(val_cases), cfg["train"])
             if s_it is not None and val_s is not None else None)
    if failure is None and device.type != "cuda":
        failure = "no GPU, peak VRAM not measured (a CPU run never passes)"
    gpu = torch.cuda.get_device_name() if device.type == "cuda" else None
    result = dict(zip(KEYS, (*peaks, s_it, wait, len(steps), val_big, val_s, hours, source["run_id"], gpu,
                             config_hash(cfg), failure is None, failure)))
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    tmp = out / "memory_test.json.tmp"
    tmp.write_text(json.dumps(result, indent=2) + "\n")
    tmp.replace(out / "memory_test.json")
    fmt = lambda v, d: "n/a" if v is None else f"{v:.{d}f}"
    print(f"peak reserved {fmt(peaks[1], 1)} MiB (allocated {fmt(peaks[0], 1)}), "
          f"{fmt(s_it, 3)} s/iter, data wait {fmt(wait, 3)} s/step, val {fmt(val_s, 1)} s/case, "
          f"projected training plus val {fmt(hours, 1)} h on {gpu}")
    print("MEASURED" if failure is None else f"FAIL: {failure}")
    return 0 if failure is None else 1


if __name__ == "__main__":
    sys.exit(main())
