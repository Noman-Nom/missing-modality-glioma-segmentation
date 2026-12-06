# Running the complete input cost study on Kaggle

This file holds the human steps of spec 0009. You run them. Training and scoring run on the Kaggle Tesla T4, and the checks and the selection run on the laptop with no GPU. Steps 0 to 4 are the pilot and the selection. Steps 5 to 11 are the proof run, the `prereg-v2` tag, seeds 43 and 44, the val compare, the preflight and the one second look at the test fold. All the code they run was committed before the pilot (spec 0009, AC-21).

**Nothing below is a result yet. No pilot number exists, and no test number of E8, E9 or E3x exists.**

| Step | Where | What | Planned GPU time |
|---|---|---|---|
| 0 | Laptop | Push the branch, pick the commit | none |
| 1 | Kaggle | The E8 memory and speed measure (AC-28) | about 1 h |
| 2 | Kaggle | E9 and E3x at seed 42: train and score, one notebook each | about 2.5 h each |
| 3 | Kaggle | E8 at seed 42: train in one notebook, score in the next | about 10 h in all |
| 4 | Laptop | Copy back, `check_complete_cost.py`, `select.py`, commit | none |
| 5 | Kaggle | The proof run of `open_test.py` on val (AC-25) | about 1 h |
| 6 | Laptop | Record the proof, tag `prereg-v2`, Release | none |
| 7 | Kaggle | Seeds 43 and 44 of the arms that go on (AC-9) | 5 h to 20 h |
| 8 | Laptop | Copy back, checks, commit `runs.toml`, val compare | none |
| 9 | Laptop | Pin, preflight, upload | none |
| 10 | Kaggle | The one test look of the new arms | about 2.1 h per run |
| 11 | Laptop | Copy back, test compare, tables, record the look | none |

Steps 0 to 4 take about 16 h. These times are projections from the confirmation runs (0.62 s per iteration), not measurements. Step 1 replaces the E8 guess with a measure. The real timings land in each `run.json`.

```bash
RUNS=experiments/0010-complete-cost/runs.toml
```

## The order (AC-22)

Each step finishes before the next starts:

1. Build steps 1, 2, 4 and 5 are committed, and the commit is pushed. `select.py` and its tests are in that commit, **before any pilot val `metrics.csv` exists** (AC-8). That matters, because `check_eval.py` in the notebooks below opens the pilot `metrics.csv` through `check_rules`.
2. The pilot: E8, E9 and E3x at seed 42, each trained, given its `metrics_val.csv`, and scored on val.
3. `check_complete_cost.py` passes on the pilot.
4. `select.py` writes `selection.json`.
5. You commit `runs.toml` and `selection.json`.
6. The proof run of AC-25 passes on the T4, and is recorded.
7. The tag `prereg-v2` and its Release.
8. Seeds 43 and 44 of the arms of AC-9, with their val evals, then `check_complete_cost.py`.
9. `runs.toml` committed, then `compare_v2.py --fold val` on that clean tree.
10. The preflight, then the upload.
11. `open_test.py --open-test` for each new arm run, from the preflighted commit.
12. `compare_v2.py --fold test`, then `make_table.py`.

Steps 0 to 9 read no test case. The test fold stays closed until step 10.

## Step 0: the commit (laptop)

The notebooks clone the public repository and check out one exact commit, so that commit must be pushed. We recommend the pushed tip of `feat/complete-input-cost` that holds build step 5 (`6e6676a` or later). Then every pilot `run.json` `git_commit` already holds the frozen comparison and test gate code, which the tag message can point to:

```bash
git push -u origin feat/complete-input-cost
git log -1 --format=%H    # the full 40 characters: paste this as COMMIT below
```

Use the same `COMMIT` for every pilot notebook, so the three arms run the same code.

## The notebook settings (steps 1, 2 and 3)

- **Accelerator** set to **GPU T4 x2**, not P100, and **Internet** on.
- **Add Input**, then **Your Datasets**: **brats-gli-train** and **brats-confirmation-test**. The second holds `runs/<run id>/` (`config.toml`, `run.json`, `metrics_val.csv`, `checkpoints/best.pt`) for all 12 confirmation models, E1 and E3 at every seed among them (`data/DATA.md`). Cell 2 copies the E1 and E3 runs out of it. It also holds val evals and the val compare record. Steps 1 to 4 never read them. The proof of step 5 reads one of them, the E3 seed 42 val eval, as its reference: a number already seen under `prereg-v1`. It holds no test number.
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
| Peak reserved VRAM | 1160.0 MiB (allocated 1040.7 MiB) |
| Seconds per iteration | 0.799 (data wait 0.010 s per step) |
| Val seconds per case | 2.4 |
| Projected training plus val hours (40000 iterations, 10 val points) | 9.6 |
| GPU, commit, date | Tesla T4 (driver 580.178.04), `7a367a1`, 2026-12-06, notebook `muhammadnomanned/cc-e8-measure` version 2, run by Claude; whole session about 32 min |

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
git push
git log -1 --format=%H    # the COMMIT of the step 5 proof
```

If `chosen` is `none`, the study stops on val: no `prereg-v2`, no new test eval, and the thesis reports the val result as a negative finding (AC-8). If `chosen` is `e3x`, the thesis words it as more training, not a new remedy.

## Step 5: the proof run (one notebook, about 1 h, before the tag)

`open_test.py` scores with the same code as `evaluate.py`, but it is a new file, so AC-25 asks for proof that it gives the same numbers. It scores the E3 seed 42 run on val, into a scratch folder, and compares every row with the `0007-confirmation` val eval of that run, which was made on the T4. Those E3 numbers were already seen under `prereg-v1`, so this reads nothing new.

Use as `COMMIT` the commit that holds `selection.json`: the code the tag will hold. The notebook settings are those of steps 1 to 3 (the T4, **brats-gli-train**, **brats-confirmation-test**). Cells 1 to 3, then:

```python
E3 = "20261106-024450-10cfa2cc"  # e3 seed42
manifest = tomllib.load(open("experiments/0007-confirmation/runs.toml", "rb"))
RUN = manifest["e3"]["seed42"]
REF = glob.glob(f"/tmp/sources/**/evals/{E3}-val/", recursive=True)
assert len(REF) == 1, f"found {len(REF)} reference evals"
sh(f"uv run python experiments/0010-complete-cost/open_test.py --run {RUN} --fold val --proof --out /kaggle/working/proof --reference {REF[0]}")
```

The last line must start `proof PASS`. It checks every row: Dice within 0.0001, HD95 within 0.01 mm, `pred_ml` within 0.1 mL. A `proof FAILED` stops the study until it is explained (AC-25). We recommend bringing the message to the main chat. `--out` must be outside `results/`, or the script refuses, so a proof can never move a real eval aside.

Record in `context/progress-tracker.md`: the date, the `COMMIT`, the `nvidia-smi` line and the `proof PASS` line.

## Step 6: the tag and the Release (laptop, no GPU)

Commit the proof record (the tracker line), push, then tag that commit. The tag must hold `selection.json`, spec 0009, the proof record and all code of build steps 1, 2, 4 and 5 (AC-10).

Write the tag message in a file first. It states exactly what had been seen at that point:

- every val and test number of E1, E3, E4 and E3b under `prereg-v1`;
- that the test cost of E3 and E4 motivated this study;
- the seed 42 pilot val numbers and `selection.json` (paste its `chosen` and the scores);
- that the comparison and the test gate code were frozen before the pilot (spec 0009, AC-21, 2026-12-06);
- that no test number of E8, E9 or E3x exists.

```bash
git tag -a prereg-v2 -F ../prereg-v2-message.txt
git push origin prereg-v2
git rev-parse prereg-v2      # the tag object hash: write it in context/progress-tracker.md
gh release create prereg-v2 --title "prereg-v2" --notes-file ../prereg-v2-message.txt
```

After the tag, a change to spec 0009 needs a dated reason, a new tag `prereg-v3` and a Release (AC-21).

## Step 7: seeds 43 and 44 (Kaggle)

Only the arms that go on (AC-9): the `chosen` arm, plus E3x when E9 is chosen. Use as `COMMIT` the tagged commit or a later one, never an earlier one. Run step 2 (E9, E3x) or step 3 (E8) again with `SEED = 43`, then `SEED = 44`, one notebook per run, with the same cells and the same resume steps. The source runs come from the same seed: `train.py` picks the E1 or E3 run of that seed from `0007-confirmation/runs.toml`.

## Step 8: copy back, checks, val compare (laptop, no GPU)

Copy each run and its `-val` eval back as in step 4, and fill the `seed43` and `seed44` slots of the arms that went on. Leave the slots of the other arms empty: `compare_v2.py` refuses a filled seed 43 or 44 of an arm that did not go on.

```bash
uv run python experiments/0010-complete-cost/check_complete_cost.py --runs $RUNS
git add experiments/0010-complete-cost/runs.toml
git commit -m "docs(complete-cost): record seeds 43 and 44"
uv run python experiments/0010-complete-cost/compare_v2.py --runs $RUNS --fold val
uv run python experiments/0010-complete-cost/make_table.py --compare results/0010-complete-cost/compare-val
```

`check_complete_cost.py` must end in `PASS`. `compare_v2.py --fold val` needs a clean tree (an untracked file counts) and writes `results/0010-complete-cost/compare-val/`, with `compare_hash_v2` in its `run.json`. From here on every step refuses a different `compare_hash_v2`, so no file of `SEALED_V2` may change.

## Step 9: the pin, the preflight, the upload (laptop, no GPU)

### The pin

Merge to `main` with a merge commit, never a squash, push, and run `git rev-parse HEAD`. That full commit is the `COMMIT` of step 10. A squash makes the commit of the val compare unreachable, and the preflight refuses that.

### The preflight

`SEALED_V2` holds shared files another feature on `main` could touch (`common/training.py`, `0003-baseline/config.toml`, `0003-baseline/check_baseline.py`, `0005-strategies/e3.toml`). After the merge, we recommend checking both seals first, so a refusal points straight at the file:

```bash
git diff --stat prereg-v1 HEAD -- $(uv run python -c "import sys; sys.path.insert(0, 'experiments'); from common.evaluation import SEALED_FILES; print(' '.join(SEALED_FILES))")
git diff --stat prereg-v2 HEAD -- $(uv run python -c "import sys; sys.path.insert(0, 'experiments/0010-complete-cost'); from open_test import SEALED_V2; print(' '.join(SEALED_V2))")
```

Both must print nothing. Then:

```bash
uv run python experiments/0010-complete-cost/compare_v2.py --runs $RUNS --fold test --preflight
```

It should end with `preflight PASS`. It runs every guard that needs no test metric (AC-24): the manifest and run checks, all val evals, the pinned `protocol_hash`, the `open_test.py` gate for each new arm run (both seals, the tag, the val record, the val `metrics.csv` hashes), and that the val compare commit is an ancestor of HEAD. On Kaggle, `open_test.py` adds two rules only a session can check: the commit is the one the preflight passed, and the GPU is the one of the val eval.

On a pass it writes `results/0010-complete-cost/compare-val/preflight-v2.json`. Every run first deletes the old file, unless a new arm `*-test` eval exists in `results/0010-complete-cost/evals/`: then the look has happened, the preflight refuses, and the file stays as it is. If it refuses, no test case has been read. We recommend bringing the message to the main chat and changing nothing by hand.

### The upload (once)

The test notebook needs the new arm run folders of the active slots (3, or 6 when E9 is chosen), their val evals, the val compare record and the preflight record. They go up as one uncompressed tar, as in `0007-confirmation/KAGGLE.md`, into a new private dataset **brats-complete-cost-test** (listed in `data/DATA.md` once made).

```bash
STAGE=../kaggle-complete-cost-stage
mkdir -p ../kaggle-complete-cost-test $STAGE/evals $STAGE/compare-val
for RUN in <each active new arm run folder from runs.toml>; do
  R=$(basename $RUN)
  mkdir -p $STAGE/runs/$R/checkpoints
  cp $RUN/config.toml $RUN/run.json $RUN/metrics_val.csv $RUN/source.json $STAGE/runs/$R/
  cp $RUN/checkpoints/best.pt $STAGE/runs/$R/checkpoints/
  cp -r results/0010-complete-cost/evals/$R-val $STAGE/evals/
done
cp results/0010-complete-cost/compare-val/run.json results/0010-complete-cost/compare-val/preflight-v2.json $STAGE/compare-val/
tar -cf ../kaggle-complete-cost-test/complete-cost-test.tar.bin -C $STAGE runs evals compare-val
stat -c %s ../kaggle-complete-cost-test/complete-cost-test.tar.bin
kaggle datasets init -p ../kaggle-complete-cost-test   # title and id: brats-complete-cost-test
kaggle datasets create -p ../kaggle-complete-cost-test # private; never pass --public
```

`data/DATA.md` already lists this dataset as planned. Fill in its size, the upload date and `isPrivate` after the look, or the `COMMIT` of step 10 would no longer be the tip.

## Step 10: the one test look (one notebook version per batch)

This is the one look at the test fold for the new arms. **It reads test cases, and that cannot be taken back.** We recommend checking that steps 5 to 9 all passed first. The gate runs before any case list, cache file or weight is read; if it refuses, nothing has been read.

**Add Input**: **brats-gli-train** and **brats-complete-cost-test**. For a later batch, also the **Output** of the version before it. Cell 1 of the notebook settings, with the `COMMIT` of step 9. The source runs cell of the pilot (E1 and E3) is not used here; the cell below takes its place.

**Cell 2: the study files, at the paths the gate expects**

`--run` must be the path `runs.toml` holds for the slot, inside the repo folder, never a `/kaggle/input` path. The gate reads the val compare record and the preflight record from the repo folder too. `results/` is git ignored, so the tree stays clean. The val evals sit in the `--out` folder, beside the test evals.

```python
BATCH, SIZE = 1, 3
WORK = "/kaggle/working/complete-cost"
OLD = glob.glob("/kaggle/input/**/complete-cost/evals", recursive=True)
if not OLD:
    TEST_TAR = glob.glob("/kaggle/input/**/complete-cost-test.tar.bin", recursive=True)[0]
    sh(f"mkdir -p {WORK}/in")
    sh(f"tar -xf {TEST_TAR} -C {WORK}/in")
    shutil.copytree(f"{WORK}/in/evals", f"{WORK}/evals")
else:
    shutil.copytree(os.path.dirname(OLD[0]), WORK)
manifest = tomllib.load(open("experiments/0010-complete-cost/runs.toml", "rb"))
record = json.load(open(f"{WORK}/in/compare-val/run.json"))
SLOTS = {}
for slot in record["run_ids"]:  # e.g. "e9_seed43"; E1 and E3 are never opened here
    arm, key = slot.split("_")
    if arm in ("e8", "e9", "e3x"):
        path = manifest[arm][key]
        shutil.copytree(f"{WORK}/in/runs/{os.path.basename(path)}", path, dirs_exist_ok=True)
        SLOTS[slot] = path
sh("mkdir -p results/0010-complete-cost/compare-val")
sh(f"cp {WORK}/in/compare-val/run.json {WORK}/in/compare-val/preflight-v2.json results/0010-complete-cost/compare-val/")
PATHS = sorted(SLOTS.values())
print(len(PATHS), SLOTS)
```

The number must be 3, or 6 when E9 was chosen. The runs come from the val compare record, so a filled pilot slot of an arm that did not go on is never opened.

**Cell 3: the test cache and its check**

```python
sh("uv run python experiments/0003-baseline/preprocess.py --folds test")
sh("uv run python experiments/0003-baseline/preprocess.py --verify")
```

The last line must read `verify ok: 255 files, 0 problem(s)`.

**Cell 4: this batch of looks and their checks**

```python
for RUN in PATHS[(BATCH - 1) * SIZE : BATCH * SIZE]:
    EVAL = f"{WORK}/evals/{os.path.basename(RUN)}-test"
    if not finished(EVAL):
        sh(f"uv run python experiments/0010-complete-cost/open_test.py --run {RUN} --fold test --open-test --out {WORK}/evals")
    sh(f"uv run python experiments/0004-missing-eval/check_eval.py {EVAL} --run {RUN}")
```

Keep the **same `COMMIT`** in every batch. If a session dies, run the same batch again with the dead version's **Output** as an input: an unfinished test folder resumes at the same commit. A finished one is never run again (`--rerun-reason` is refused on test). If the session got another GPU, the gate refuses: set the accelerator back to the T4 and run again; nothing of the refused run was read.

## Step 11: after the look (laptop, no GPU)

Copy each `complete-cost/evals/<run id>-test/` from the last **Output** into `results/0010-complete-cost/evals/`, keeping every file. Copy `complete-cost/in/compare-val/preflight-v2.json` over the laptop copy, with no comparison: that is the record the gate read. Then:

```bash
uv run python experiments/0010-complete-cost/compare_v2.py --runs $RUNS --fold test
uv run python experiments/0010-complete-cost/make_table.py --compare results/0010-complete-cost/compare-test
```

Record the look in `context/progress-tracker.md`: the date, the commit and the eval ids (AC-26). Then fill in the `data/DATA.md` entry of **brats-complete-cost-test** (size, upload date, `isPrivate`).

**No margin, label, region, pattern or rule changes after the first new test eval. A number that disappoints stays in the thesis.** The headline "the complete input cost is removed" is written only if H5 is `equivalent` or `gain` for both TC and ET, and H6 is `not worse` for all 3 regions (AC-17).
