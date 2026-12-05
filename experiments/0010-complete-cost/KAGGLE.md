# Running the complete input cost study on Kaggle

This file holds the human steps of spec 0009. You run them. Training and scoring run on the Kaggle Tesla T4, and the checks and the selection run on the laptop with no GPU. This version covers the steps up to the selection (build step 3). The later steps (the proof run, the `prereg-v2` tag, seeds 43 and 44, the second test look) are added with build step 5.

**Nothing below is a result yet. No pilot number exists, and no test number of E8, E9 or E3x exists.**

| Step | Where | What | Planned GPU time |
|---|---|---|---|
| 0 | Laptop | Push the branch, pick the commit | none |
| 1 | Kaggle | The E8 memory and speed measure (AC-28) | about 1 h |
| 2 | Kaggle | E9 and E3x at seed 42: train and score, one notebook each | about 2.5 h each |
| 3 | Kaggle | E8 at seed 42: train in one notebook, score in the next | about 10 h in all |
| 4 | Laptop | Copy back, `check_complete_cost.py`, `select.py`, commit | none |

In all, about 16 h. These times are projections from the confirmation runs (0.62 s per iteration), not measurements. Step 1 replaces the E8 guess with a measure. The real timings land in each `run.json`.

```bash
RUNS=experiments/0010-complete-cost/runs.toml
```

## The order (AC-22)

Each step finishes before the next starts:

1. Build steps 1 and 2 are committed, and the commit is pushed. `select.py` and its tests are in that commit, **before any pilot val `metrics.csv` exists** (AC-8). That matters, because `check_eval.py` in the notebooks below opens the pilot `metrics.csv` through `check_rules`.
2. The pilot: E8, E9 and E3x at seed 42, each trained, given its `metrics_val.csv`, and scored on val.
3. `check_complete_cost.py` passes on the pilot.
4. `select.py` writes `selection.json`.
5. You commit `runs.toml` and `selection.json`.

Nothing here reads a test case. The test fold stays closed until `prereg-v2`, much later.

## Step 0: the commit (laptop)

The notebooks clone the public repository and check out one exact commit, so that commit must be pushed. We recommend the last commit of build step 2 or any later one on `feat/complete-input-cost`, never one before it:

```bash
git push -u origin feat/complete-input-cost
git log -1 --format=%H    # the full 40 characters: paste this as COMMIT below
```

Use the same `COMMIT` for every pilot notebook, so the three arms run the same code.

## The notebook settings (steps 1, 2 and 3)

- **Accelerator** set to **GPU T4 x2**, not P100, and **Internet** on.
- **Add Input**, then **Your Datasets**: **brats-gli-train** and **brats-confirmation-test**. The second holds `runs/<run id>/` (`config.toml`, `run.json`, `metrics_val.csv`, `checkpoints/best.pt`) for all 12 confirmation models, E1 and E3 at every seed among them (`data/DATA.md`). Cell 2 copies the E1 and E3 runs out of it. It also holds val evals and the val compare record, which we never read here, and no test number.
- Put each cell below in its own notebook cell, in order. Click **Save Version**, choose **Save & Run All (Commit)**, and close the browser if you like.
- When a version finishes, open it, go to the **Logs**, and paste into the main chat the last 2 lines of each command, plus the `nvidia-smi` line and the `git log` line. Then download the **Output**.

**Cell 1: code at one exact commit.** The same as cell 1 of `experiments/0007-confirmation/KAGGLE.md`: a full clone, `COMMIT` checked, `uv sync --frozen`, the data unpacked, and the stop unless the count is **1251**.

```python
COMMIT = "paste the full 40 character commit here"
%env UV_PROJECT_ENVIRONMENT=/tmp/venv
%env UV_LINK_MODE=copy
%env BRATS_TRAIN_DIR=/tmp/brats/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
import glob, hashlib, json, os, shutil, subprocess, tomllib

def sh(cmd):
    get_ipython().system(cmd)
    if get_ipython().user_ns["_exit_code"] != 0:
        raise RuntimeError(f"stopped, this command failed: {cmd}")

def finished(folder):
    path = f"{folder}/run.json"
    return os.path.exists(path) and json.load(open(path))["status"] == "ok"

URL = "https://github.com/Noman-Nom/missing-modality-glioma-segmentation.git"
subprocess.run(["git", "clone", "-q", URL, "/tmp/repo"], check=True)
subprocess.run(["git", "-C", "/tmp/repo", "checkout", "-q", COMMIT], check=True)
HEAD = subprocess.run(["git", "-C", "/tmp/repo", "rev-parse", "HEAD"], check=True,
                      capture_output=True, text=True).stdout.strip()
assert len(COMMIT) == 40, f"COMMIT must be the full 40 characters: {COMMIT}"
assert HEAD == COMMIT, f"checked out {HEAD}, not {COMMIT}"
%cd /tmp/repo
!git log --oneline -1
sh("pip install -q uv")
sh("uv sync --frozen")
!nvidia-smi --query-gpu=name,driver_version --format=csv,noheader
DATA_TAR = glob.glob("/kaggle/input/**/brats-gli-train.tar.bin", recursive=True)[0]
sh("mkdir -p /tmp/brats")
sh(f"tar -xf {DATA_TAR} -C /tmp/brats")
CASES = len(glob.glob(os.environ["BRATS_TRAIN_DIR"] + "/*"))
print(CASES)
if CASES != 1251:
    raise RuntimeError(f"stopped, expected 1251 cases, found {CASES}")
```

**Cell 2: the E1 and E3 runs, at the exact paths of `runs.toml`.** `train.py` finds the teacher (E1) and the start model (E3) only at the repo relative paths in `experiments/0007-confirmation/runs.toml`, and refuses with exit 2 otherwise. So this cell copies each of the 6 runs to its path inside `/tmp/repo`, then checks every `best.pt` against the sha256 of the laptop copy. If one differs, the cell stops: `check_complete_cost.py` would later refuse every run made from it.

```python
BEST_SHA256 = {
    "20261103-023817-f9b3afb6": "975f56a148af15c01714f397aa4f248f518adda11d55e0de8f8155517d521a58",  # e1 seed42
    "20261108-013008-fe831acb": "2bcc4bd8a7efce62154a42474ef60e3d681c3b1813faf452b2d2142d45fae216",  # e1 seed43
    "20261110-014951-9c894cc5": "37c5edf4f684a120243662d9f51ab12a4e30fc0dec34486fb32c04fca3668c85",  # e1 seed44
    "20261106-024450-10cfa2cc": "c75bd03fc6b163c11854d13b308a008ef14426cee70ee9f4a13022eef2ccae30",  # e3 seed42
    "20261117-145539-f110b104": "2596ed727d9079995610087524fa7f67091ff00e66f6777f042b04d0425a77f8",  # e3 seed43
    "20261118-113021-6fb1f480": "aa09b6124b5852a8f143771f3d21095a084f97ec5cda35fbed54be2bd60234b1",  # e3 seed44
}
SRC_TAR = glob.glob("/kaggle/input/**/confirmation-test.tar.bin", recursive=True)[0]
sh("mkdir -p /tmp/sources")
sh(f"tar -xf {SRC_TAR} -C /tmp/sources")
manifest = tomllib.load(open("experiments/0007-confirmation/runs.toml", "rb"))
for arm in ("e1", "e3"):
    for path in manifest[arm].values():
        run_id = os.path.basename(path)
        found = glob.glob(f"/tmp/sources/**/runs/{run_id}/", recursive=True)
        assert len(found) == 1, f"{run_id}: found {len(found)} copies"
        shutil.copytree(found[0], path, dirs_exist_ok=True)
        digest = hashlib.sha256(open(f"{path}/checkpoints/best.pt", "rb").read()).hexdigest()
        assert digest == BEST_SHA256[run_id], f"{run_id}: best.pt sha256 differs from the laptop"
        print(arm, run_id, "ok")
```

You should see 6 lines ending in `ok`.

**Cell 3: the cache and its check**

```python
sh("uv run python experiments/0003-baseline/preprocess.py")
sh("uv run python experiments/0003-baseline/preprocess.py --verify")
```

The last line must read `verify ok: 996 files, 0 problem(s)`. The cache takes about 35 GB of `/tmp`.

## Step 1: the E8 memory and speed measure (one notebook, about 1 h)

Before any pilot training (AC-28). E8 runs the frozen E1 teacher on every patch, so its memory and time are not those of E3. Cells 1 to 3, then:

**Cell 4: the measure**

```python
OUT = "/kaggle/working/results/0010-complete-cost"
sh(f"uv run python experiments/0010-complete-cost/memory_test.py --out {OUT}")
```

It runs 200 training steps of `e8.toml` with the teacher bound, as `train.py` binds it, then a val phase on the 2 largest val cases with the teacher still in memory. The last 2 lines give the peak reserved VRAM, the seconds per iteration, the val seconds per case and the projected training plus val hours, then `MEASURED`. It is a measure, not a gate: no laptop limit applies on the T4 (ADR 0002). It fails only on out of memory or with no GPU. Paste the 2 lines into the main chat, and we copy them into the table below.

| Measure | Value |
|---|---|
| Peak reserved VRAM | not measured yet |
| Seconds per iteration | not measured yet |
| Val seconds per case | not measured yet |
| Projected training plus val hours (40000 iterations, 10 val points) | not measured yet |
| GPU, commit, date | not measured yet |

If the projected training plus val hours, plus about 1.5 h of setup and caching, are over about 11 h, E8 training will not fit one 12 h session. Bring that to the main chat before step 3. A resume (below) still works, but each resume reseeds the loader and is counted.

## Step 2: E9 and E3x at seed 42 (one notebook each, about 2.5 h)

Each trains 8000 iterations from the E3 seed 42 `best.pt`, then is scored in the same session. Cells 1 to 3, then:

**Cell 4: which arm, and training**

```python
NAME, SEED = "e9", 42  # then "e3x", 42 in the second notebook
CONFIG = f"experiments/0010-complete-cost/{NAME}.toml"
OUT = "/kaggle/working/results/0010-complete-cost"
RUNS, EVALS = f"{OUT}/runs", f"{OUT}/evals"
sh(f"uv run python experiments/0010-complete-cost/train.py --config {CONFIG} --seed {SEED} --out {RUNS}")
```

Its first line names the source: `e9: init e3 seed 42 run 20261106-024450-10cfa2cc (best.pt sha256 c75bd03fc6b1)`.

**Cell 5: scoring and checks**

```python
RUN = sorted(glob.glob(f"{RUNS}/2*/"))[-1].rstrip("/")
EVAL = f"{EVALS}/{os.path.basename(RUN)}-val"
print(RUN)
sh(f"uv run python experiments/0003-baseline/evaluate.py --run {RUN}")
if not finished(EVAL):
    sh(f"uv run python experiments/0004-missing-eval/evaluate.py --run {RUN} --fold val --out {EVALS}")
sh(f"uv run python experiments/0004-missing-eval/check_eval.py {EVAL}")
```

The first command is the E1 script. It gives the run its `metrics_val.csv`, which `check_eval.py` compares with pattern 1 of the sweep (AC-5). `check_eval.py` must end in `PASS`. We skip `check_baseline.py` here on purpose: it expects the 40000 iterations of E1. `check_complete_cost.py` on the laptop holds the right rules for these arms.

We recommend you read only the PASS or FAIL lines, not the pilot scores, until all three arms are done.

## Step 3: E8 at seed 42 (two notebooks, about 10 h in all)

By default, E8 trains in one session and is scored in the next (AC-28), so a long training never shares a 12 h session with a 1 h sweep. The teacher input, **brats-confirmation-test**, is attached to **both** sessions, and to any resume, because `train.py` resolves and hashes the teacher every time.

**Notebook A, training.** Cells 1 to 3, then cell 4 of step 2 with `NAME, SEED = "e8", 42`. Its first line names the teacher: `e8: teacher e1 seed 42 run 20261103-023817-f9b3afb6 (best.pt sha256 975f56a148af)`.

**Notebook B, scoring.** The same settings and inputs, plus **Add Input**: the **Output** of notebook A. Cells 1 to 3, then:

```python
NAME, SEED = "e8", 42
OUT = "/kaggle/working/results/0010-complete-cost"
RUNS, EVALS = f"{OUT}/runs", f"{OUT}/evals"
OLD = sorted(glob.glob("/kaggle/input/**/results/0010-complete-cost/", recursive=True))[-1]
shutil.copytree(OLD, OUT, dirs_exist_ok=True)
RUN = sorted(glob.glob(f"{RUNS}/2*/"))[-1].rstrip("/")
assert finished(RUN), f"{RUN} did not finish; resume it first (below)"
```

then cell 5 of step 2 as it is.

### After a session dies

Every finished val point is on disk, so nothing finished is lost if the output survives. If a dead version shows no **Output**, the run starts again from cell 1, with its reason in the tracker.

1. Make a new notebook (or a new version) with the same settings and inputs, including **brats-confirmation-test**. Also **Add Input**: the dead version's **Output**.
2. Keep the **same `NAME`, `SEED` and `COMMIT`**. Run cells 1 to 3 again. Cell 2 puts the source runs back at their paths, so the resume can check `source.json` again.
3. **Do not run cell 4**, because it would start a second run. Put this cell in its place:

```python
OUT = "/kaggle/working/results/0010-complete-cost"
RUNS, EVALS = f"{OUT}/runs", f"{OUT}/evals"
OLD = sorted(glob.glob("/kaggle/input/**/results/0010-complete-cost/", recursive=True))[-1]
shutil.copytree(OLD, OUT, dirs_exist_ok=True)
RUN = sorted(glob.glob(f"{RUNS}/2*/"))[-1].rstrip("/")
if os.path.exists(f"{RUN}/train.pid"):
    os.remove(f"{RUN}/train.pid")  # a process number from the old machine can match a live one here
if not finished(RUN):
    sh(f"uv run python experiments/0010-complete-cost/train.py --resume {RUN}")
```

4. Run cell 5 as it is (for E8, in notebook B as above). It repeats the E1 script, which only writes `metrics_val.csv` again, and it resumes a sweep that stopped partway.

A resume refuses a run whose `source.json` is missing or no longer matches the manifest and the `best.pt` hash. A resume reseeds the loader, so that run's later patches no longer match E3's. `run.json` records the count of resumes.

**The repeat rule (AC-6).** Repeat a run only if it failed, or a named check failed (`check_eval.py`, or `check_complete_cost.py` below, which includes a `best_score` under `BEST_SCORE_MIN`). A low score is never a reason. Write the reason in `context/progress-tracker.md`, and keep the old run id in `runs.toml`:

```toml
[replaced]
20261210-010203-abcd1234 = "e9 seed42: check_eval failed on <what>"
```

A slot gets at most 2 repeats.

## Step 4: copy back, check, select (laptop, no GPU)

From the **Output** of each notebook, copy `runs/<run id>/` into `results/0010-complete-cost/runs/` and `evals/<run id>-val/` into `results/0010-complete-cost/evals/`, keeping every file. Fill the 3 `seed42` slots of `[e8]`, `[e9]` and `[e3x]` in `runs.toml` with their paths, for example `seed42 = "results/0010-complete-cost/runs/20261210-010203-abcd1234"`. Leave seeds 43 and 44 empty.

```bash
uv run python experiments/0010-complete-cost/check_complete_cost.py --runs $RUNS
```

It must end in `PASS: 3 run(s) checked`. It reads run files only, no eval. If it fails, we recommend bringing the failure to the main chat before running `select.py`.

```bash
uv run python experiments/0010-complete-cost/select.py --runs $RUNS
```

It refuses (exit 2, nothing written) unless `select.py` is committed with no edits, every seed 42 slot of E1, E3, E8, E9 and E3x is filled, and all 5 val evals pass `check_rules` with the same subjects. E1 and E3 are read from `results/0007-confirmation/evals/`, not rescored. It prints each arm's `complete_tcet` and `incomplete`, then `eligible` and `chosen`. Run it twice: the second `results/0010-complete-cost/selection.json` must be byte identical (`sha256sum` both times). Then:

```bash
cp results/0010-complete-cost/selection.json experiments/0010-complete-cost/selection.json
git add experiments/0010-complete-cost/runs.toml experiments/0010-complete-cost/selection.json
git commit -m "docs(complete-cost): record the seed 42 pilot and the selection"
```

If `chosen` is `none`, the study stops on val: no `prereg-v2`, no new test eval, and the thesis reports the val result as a negative finding (AC-8). If `chosen` is `e3x`, the thesis words it as more training, not a new remedy.
