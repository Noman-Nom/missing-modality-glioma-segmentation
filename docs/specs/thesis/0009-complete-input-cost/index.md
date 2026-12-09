# 0009. Remove the complete input cost: a val only pilot of three remedies, then a second preregistered test look

**Date**: 2026-12-05
**Status**: In Progress

## Summary

On the test fold, E3 and E4 lose about 0.021 to 0.026 Dice on TC and ET when all four sequences are present, compared with E1. This spec tries three cheap ways to remove that cost: distillation from E1 (E8), a short complete input fine tune of E3 (E9), and E3 simply trained longer with dropout (E3x, the fair control for E9). A pilot at seed 42 picks one on val only, by a rule fixed here before any pilot number exists. The winner then gets seeds 43 and 44, a new public tag `prereg-v2` fixes the hypotheses, and only then are the new models scored once on the test fold. No sealed file of `prereg-v1` changes, so the old protocol, its hashes and its verdicts stay as they are.

## Requirements

**User stories**:
- As the researcher, I want a strategy that keeps dropout robustness without the complete input cost, so that the paper can offer a remedy, not only a problem.
- As the researcher, I want the choice between remedies made on val by a rule written in advance, so that the already opened test fold cannot steer it.
- As the researcher, I want a fair control for extra training time, so that a reviewer cannot say the fine tune only won because it trained longer.
- As the researcher, I want the second test look preregistered in public, so that it counts as a confirmation and not a search.

**Acceptance criteria**:

*Arms*

- **AC-1 Three candidate arms.** All three are new folders of `experiments/0010-complete-cost/` and train with the E1 model, data, patch and val settings.
  - **E8 (distillation)**: `e8.toml` is `experiments/0005-strategies/e3.toml` plus a `[distill]` section with `teacher = "e1"` and `alpha = 0.5`, nothing else changed. It trains 40000 iterations from scratch.
  - **E9 (complete input fine tune)**: `e9.toml` is the E1 config (no `[strategy]`) with `[train]` changed to `iterations = 8000`, `val_every = 1000`, `warmup = 200`, `lr = 1e-4`, plus `[finetune]` with `init = "e3"`. It starts from the E3 `best.pt` of the same seed and trains on complete input only.
  - **E3x (dropout, trained longer)**: `e3x.toml` is `e9.toml` plus `[strategy] name = "dropout"`. It starts from the same E3 `best.pt` and keeps dropout, so E9 and E3x differ only in `[strategy]`.
  All three pick `best.pt` by the unchanged rule of `common/training.py`: the best val score at pattern 1, the same rule as E1 and E3. E8 gets 10 val points, E9 and E3x get 8. Optimiser, scheduler and scaler start fresh for E9 and E3x (zero AdamW moments, a new warmup). With the same seed, the data loader and the hook stream replay the first 8000 patches and drops that E3 saw, which is accepted and disclosed.
  No arm, seed or setting is added or tuned after this spec, except through AC-21.
- **AC-2 The distillation target.** `distill_hook(batch, rng, teacher, alpha)` in `experiments/0010-complete-cost/hooks.py` runs the frozen teacher on the complete batch image, in eval mode, float32, under `torch.no_grad()`, takes `p = sigmoid(teacher logits)`, then calls `common.strategies._drop(batch, rng)` exactly once, and returns the dropped image with the label `(1 - alpha) * y + alpha * p`. The loss code is not changed: `Trainer.step` applies its Dice plus BCE loss to this soft label. A test proves, on a fixed `rng` state, that the drawn pattern ids and the dropped image equal those of `dropout_hook`, so E8 sees exactly the patches and drops of E3 at the same seed, and only its label differs. A test proves `alpha = 0` gives back the hard label.
- **AC-3 Start weights.** `train()` in `common/training.py` gains one keyword, `init_state=None`, and passes it to `_loop`, where `Trainer` is built. `init_state` is the model state dict only, `torch.load(best.pt)["model"]`. When it is given and the run is not a resume, `_loop` loads it into `tr.model` right after `Trainer` is built and before the first step. On a resume, `load_full_state` runs as now and `init_state` is ignored. With the default `None`, every existing path behaves exactly as before, proven by the existing determinism tests and one new test that compares a few steps with and without the keyword. A resume ignores `init_state`, because `last.pt` holds the full state.
- **AC-4 Provenance.** `experiments/0010-complete-cost/train.py --config <e8|e9|e3x>.toml --seed N --out <dir>` is a copy of `experiments/0003-baseline/train.py` (config load, `--quick` and `--seed` overrides, splits, `make_run_dir`, the cache guard and the resume guards of spec 0003, AC-11), changed only as this AC says. It resolves the teacher (E8) or the start model (E9, E3x) from `experiments/0007-confirmation/runs.toml` by arm and seed, and refuses with exit 2 if that run is missing, not `ok`, or has a different seed. It writes `source.json` into the run folder before the first step: `arm`, `role` (`teacher` or `init`), `run_id`, `run_path`, `best_sha256`. On resume it checks the file again and refuses a mismatch. A resume with `source.json` missing is refused. `--quick` still resolves and hashes the source run, at seed 42. For E8, `train.py` loads the teacher before `train()` is called, on the training device, calls `.eval()`, sets `requires_grad_(False)`, and binds it into the hook with `functools.partial(distill_hook, teacher=teacher, alpha=alpha)`, so the hook keeps the `(batch, rng)` signature that `Trainer.step` calls. E9 uses `keep_batch`, E3x uses `dropout_hook`, all use `keep_image` at val. Teacher peak memory on the T4 is measured by AC-28, and no laptop limit applies to full runs (ADR 0002).
- **AC-5 Checks per run.** After each training, the human runs the unchanged `experiments/0003-baseline/evaluate.py --run R` on the same GPU, which writes `R/metrics_val.csv`. `check_rules` needs that file for its pattern 1 tie out, so no val eval of R can pass without it. `experiments/0010-complete-cost/check_complete_cost.py --runs runs.toml` exits 1 and prints every failure unless, for each filled slot: `run.json` status is `ok` and `quick` is false; `seed` equals the slot; `iterations` equals the config and the val log has `iterations / val_every` points; `metrics_val.csv` exists; `source.json` exists, names the run that `0007-confirmation/runs.toml` holds for that arm and seed, and its `best_sha256` equals the sha256 of that `best.pt` now; the saved config, with `seed` removed, equals its base with exactly the AC-1 changes (base `experiments/0005-strategies/e3.toml` for E8, `experiments/0003-baseline/config.toml` for E9 and E3x), checked by its own function, because `check_strategy.py` refuses extra sections; `best_score` is at least `BEST_SCORE_MIN` (0.60), read from `check_baseline.py` by `importlib` as the other checkers do; and `git diff --quiet prereg-v1 <run commit> -- <SEALED_FILES>` holds. `0010-complete-cost` joins the folder set in `tests/test_experiment_scripts.py`.
- **AC-6 Repeat rule.** As spec 0006, AC-6: a run is repeated only on failure or a failed named check, at most 2 times per slot, the replaced id stays in `runs.toml` under `[replaced]` with its reason, and a low score is never a reason.

*Pilot and selection (val only)*

- **AC-7 Pilot.** At seed 42, E8, E9 and E3x are trained, each gets its `metrics_val.csv` (AC-5), and each is scored on val with the unchanged `experiments/0004-missing-eval/evaluate.py --fold val --out results/0010-complete-cost/evals`. The comparators are the seed 42 val evals of E1 and E3 in `results/0007-confirmation/evals/`, not rescored.
- **AC-8 The selection rule.** `experiments/0010-complete-cost/select.py` is committed, with its tests, before any pilot val `metrics.csv` is opened by anything, `check_rules` included. It finds each `<run id>-val` folder by the run id from `runs.toml`, in `results/0010-complete-cost/evals/` first, then `results/0007-confirmation/evals/`, and runs `check_rules` on each before scoring. On val, seed 42, with values unrounded and per subject first:
  - `complete_tcet` = mean over subjects of the mean of TC and ET Dice at pattern 1.
  - `incomplete` = mean over subjects of the mean of the 3 regions over patterns 2 to 15.
  - A candidate is **eligible** if its `complete_tcet` is strictly above that of E3, and its `incomplete` is at least that of E3 minus 0.015.
  - The **chosen** arm is the cheapest among all eligible arms whose `complete_tcet` is within 0.002 of the highest, in the cost order E3x, E9, E8. If E3x is chosen, the thesis words the result as more training, not a new remedy. Eligibility means better than E3 on val, not that the cost is removed.
  - If none is eligible, `selection.json` says `none`, the study stops on val, no `prereg-v2` is made, no new test eval runs, and the thesis reports the val result as a negative finding.
  `select.py` writes `results/0010-complete-cost/selection.json` with each arm's two scores, the E1 and E3 scores, the eval ids and sha256 of each `metrics.csv` read, `eligible`, `chosen`, and `code_commit`, the last commit that changed `select.py`. A second run on the same evals gives a byte identical file. The file is copied into `experiments/0010-complete-cost/selection.json` and committed.
- **AC-9 Arms that go on.** The chosen arm gets seeds 43 and 44, and its pilot run fills its `seed42` slot, not retrained. That seed was selected, so `per_seed.csv` also reports, for every contrast of AC-16, one more row with seed `43+44`: each arm in the contrast (X, E1, E3, and E3x for H8, which exists only when X is E9) averaged per subject over seeds 43 and 44 only, then compared as AC-15 does, for both metrics (Dice and HD95) and both levels (complete and incomplete), as the 3 seed rows are. Descriptive, no p value, no label. `make_table.py` puts these rows in the seeds table. (Amended 2026-12-06, see AC-21.) If the chosen arm is E9, E3x also gets seeds 43 and 44, as its control. If it is E3x or E8, no other new arm goes on. The comparator arms are always E1 and E3, all 3 seeds, from `0007-confirmation`.

*Protocol*

- **AC-10 Public tag `prereg-v2`.** An annotated tag on the commit that holds `selection.json`, this spec, the proof record of AC-25, and all code of build steps 1, 2, 4 and 5, made before seeds 43 and 44 start. The human pushes it and publishes a GitHub Release. The tag object hash goes in `context/progress-tracker.md`. The tag message states exactly what had been seen: every val and test number of E1, E3, E4 and E3b under `prereg-v1`, that the test cost of E3 and E4 motivated this study, the seed 42 pilot val numbers and `selection.json`, that the comparison code was frozen before the pilot (AC-21, 2026-12-06), and that no test number of E8, E9 or E3x exists.
- **AC-11 No sealed file of `prereg-v1` moves.** No commit of this feature changes a file in `SEALED_FILES`, so `protocol_hash`, `compare_hash`, `EXPECTED_PROTOCOL_HASH` and `SEALED_HASH` stay as they are, and the `prereg-v1` verdicts and the thesis build stay valid. A test proves `git diff --quiet prereg-v1 HEAD -- <SEALED_FILES>`.
- **AC-12 The v2 seal.** `SEALED_V2` in `experiments/0010-complete-cost/open_test.py` lists, in this order: `hooks.py`, `train.py`, `select.py`, `compare_v2.py`, `open_test.py` of this folder, `experiments/common/training.py`, `experiments/0010-complete-cost/check_complete_cost.py`, `experiments/0003-baseline/check_baseline.py` (it holds `BEST_SCORE_MIN`), `experiments/0005-strategies/e3.toml` and `experiments/0003-baseline/config.toml` (the bases `check_complete_cost.py` builds the expected configs from), and `experiments/0010-complete-cost/selection.json` (it names X), 11 files in all. `compare_hash_v2()` is the sha256 over the bytes of `SEALED_FILES` then `SEALED_V2`, in that order. It is called only after `selection.json` is committed (AC-22); tests build it in a temporary repo. A test pins this exact tuple. Because the AC-23 gate diffs `SEALED_V2` against `prereg-v2`, an edit of `chosen` after the tag is refused. `make_table.py` stays outside the seal, as the `prereg-v1` tables script does, because its verdict words come from `verdict.txt`. (The last five entries amended 2026-12-06, see AC-21.) `compare_v2.py --fold val` stores it, and every later step refuses a different one.

*Manifest and comparison*

- **AC-13 Run manifest.** `experiments/0010-complete-cost/runs.toml` has `[e1]` and `[e3]` with the same 6 paths as `0007-confirmation/runs.toml`, plus `[e8]`, `[e9]`, `[e3x]` with `seed42`, `seed43`, `seed44`, and `[replaced]`. Slots of arms that did not go on (AC-9) stay empty and are skipped. The human fills it in.
- **AC-14 Guards.** `compare_v2.py --runs runs.toml --fold val|test` exits 2, writes nothing and prints every failed rule, unless: X is read from `chosen` in the committed `experiments/0010-complete-cost/selection.json` (never the copy in `results/`), and the file exists, parses, and names one of `e8`, `e9`, `e3x` (a missing file, `none`, or any other value is refused); no seed 43 or 44 slot is filled for a new arm that did not go on (AC-9); every slot of each active arm is filled (so a missing seed 43 or 44 of X, or of E3x when X is E9, is refused) with no run id repeated; `check_complete_cost.py` rules hold; the comparator rows equal `0007-confirmation/runs.toml`; `protocol_hash` of every eval equals `EXPECTED_PROTOCOL_HASH`; `fold`, `n_cases`, `splits_sha256`, `gpu` and the case set are equal across all evals; `check_rules` is empty for each eval; no Dice or HD95 is infinite; on `--fold val` the tree is clean, as in spec 0006, AC-10; on `--fold test`, `compare_hash_v2` equals the val record's, and every new arm test eval descends from `prereg-v2` and was made at the commit in `preflight-v2.json`. Comparator evals are those of `0007-confirmation/evals/`, val and test, read as they are.
- **AC-15 Seed averaging and statistics.** As spec 0006, AC-11: per subject, region and pattern, an arm's value is the mean over its 3 seeds; `n` is the number of subjects; `bootstrap_indices(n_subjects, resamples, seed)` once per fold with subjects sorted by case, with `resamples` and `seed` from the eval config. `incomplete` per subject is the mean over patterns 2 to 15. `compare_v2.py` imports only `common/`, never `0007-confirmation`. A test that imports both proves that `compare_v2.py` gives the same `mean_diff`, CI, label and seed counts as `compare_seeds.py` for E3 minus E1 on a toy table.
- **AC-16 Hypotheses.** For the chosen arm X (the `chosen` value of the committed `selection.json`, AC-14), on Dice, per region WT, TC, ET, with the margin 0.015 and the seed rule of spec 0006, AC-32:
  - **H5 (cost removed)**: X minus E1 at pattern 1. The 4 labels of spec 0006, AC-14, from one 95% CI: `equivalent`, `cost`, `gain`, `inconclusive`. Seed check: `seeds_within` for `equivalent`, `seeds_agree` for `cost` and `gain`.
  - **H6 (robustness kept)**: X minus E3 at `incomplete`. `not worse` if the lower bound of the 90% CI is above minus 0.015, else `not shown`. Seed check: `seeds_not_worse`, each seed `mean_diff` above minus 0.015.
  - **H7 (better than E3 on complete input)**: X minus E3 at pattern 1. `gain` if the lower bound of the 95% CI is above 0, else `no gain`. Seed check: `seeds_agree`, each seed `mean_diff` above 0.
  - **H8 (only if X is E9)**: E9 minus E3x at pattern 1, the 4 labels of H5. It says whether the fine tune beats the same extra training with dropout.
  A seed check that fails turns a claim into `split`. Each line prints `mean_diff`, `median_diff`, the CI, the counts and `p_raw` from `paired_wilcoxon`, which does not change the label. No Holm correction: each line is its own label, and the headline claim below needs all of its lines, so it is an intersection union test.
- **AC-17 Headline claim.** The thesis writes "the complete input cost is removed" only if, on test, H5 is `equivalent` or `gain` for both TC and ET, and H6 is `not worse` for all 3 regions. Any other outcome is reported as it is, with its labels. `split` and `inconclusive` are never written as no cost.
- **AC-18 Descriptive rows.** `compare_v2.py` also writes, with 95% CIs and no verdict: X minus E1 and X minus E3 per pattern (`patterns.csv`, Holm over 15 per line, as spec 0006); `per_seed.csv` for every contrast of AC-16; and a **router** reference, which takes E1 at pattern 1 and E3 at patterns 2 to 15, compared with X at `complete` and `incomplete`. Its numbers come from evals already seen, and the caption says so.
- **AC-19 Outputs.** `results/0010-complete-cost/compare-<fold>/` holds `summary.csv`, `patterns.csv`, `per_seed.csv`, `verdict.txt`, then `run.json` last, in the schemas of *Feature design*. Two runs give byte identical CSVs and verdict. A finished folder is refused unless `--rerun-reason "<text>"` is given. `verdict.txt` line templates, format only:

```text
H5 TC: equivalent (X-E1, arm=e9, mean_diff=-0.000000, median_diff=-0.000000, ci=[-0.000000, +0.000000], min_margin=0.000000, seeds_agree=0/3, seeds_within=0/3, p_raw=0)
H6 TC: not worse (X-E3, arm=e9, mean_diff=+0.000000, ci90_low=-0.000000, seeds_not_worse=0/3, p_raw=0)
H7 TC: gain (X-E3, arm=e9, mean_diff=+0.000000, ci_low=+0.000000, seeds_agree=0/3, p_raw=0)
H8 TC: inconclusive (E9-E3x, mean_diff=+0.000000, ci=[-0.000000, +0.000000], seeds_agree=0/3, seeds_within=0/3, p_raw=0)
```

- **AC-20 Tables.** `experiments/0010-complete-cost/make_table.py --compare <dir>` writes `writing/tables/0010-complete-cost-<fold>-{summary,patterns,seeds,router}.tex`, reading only the compare folder and taking verdict words from `verdict.txt`. Captions give n, the 3 seeds, the fold, and start `Development fold, not a test result.` or `Test fold, second preregistered look (prereg-v2).` It exits 1, leaving old tables, if `run.json` is not `ok`.

*Test opening (second look)*

- **AC-21 Amendment path.** Before the `prereg-v2` tag, a change to this spec needs a dated reason here. After the tag and before the new test evals, a change needs a dated reason, a new tag `prereg-v3` and a Release. After the first new test eval, none.
  **Amendments before the tag:**
  - **2026-12-06, four build choices recorded.** State when written: no pilot run, no pilot val number, no `selection.json`, no `results/0010-complete-cost/` folder and no stored `compare_hash_v2` existed; all `seed42` slots of `[e8]`, `[e9]`, `[e3x]` were empty. So none of these changes could be steered by a pilot or test number of a new arm.
    1. *Build step 4 before the pilot* (AC-22, Build plan, State transitions). Step 4 (`compare_v2.py`, `make_table.py`, the seal constants in `open_test.py`) was committed in `201b43c`, before the pilot. Reason: it reads no pilot data and refuses to run without a committed `selection.json`, so freezing the comparison earlier only fixes more of the protocol before any new number exists.
    2. *X comes from the committed `selection.json`* (AC-14, AC-16, Value sourcing). Reason: one file in git names X, so the comparison cannot pick an arm by hand, and filled seeds 43 or 44 of an arm that did not go on are refused.
    3. *The "seeds 43 and 44 alone" rows are one averaged row, seed `43+44`* (AC-9, Data model). Reason: averaging the two unselected seeds per subject gives one row per contrast that carries no selection bias, in the same form as the 3 seed row, instead of two noisy single seed rows that `per_seed.csv` already holds.
    4. *Five files join `SEALED_V2`* (AC-12): `check_complete_cost.py`, `0003-baseline/check_baseline.py`, `0005-strategies/e3.toml`, `0003-baseline/config.toml` and `selection.json`. Reason: `compare_v2.py` runs its AC-14 run checks through `check_complete_cost.py`, which reads `BEST_SCORE_MIN` from `check_baseline.py` and builds the expected configs from the two tomls, and `selection.json` names X. Without them in the seal, an edit after the tag could loosen a guard or change X without moving `compare_hash_v2` or tripping the AC-23 diff. The three extra files were added after a cross check on another model. No hash is stored yet, so nothing recorded breaks. The code change lands in build step 5.
  - **2026-12-06, build step 5 before the pilot too.** Same state as above: no pilot run, no pilot number, no `selection.json`. Chosen by the human in `/develop` (option "Build now, amend AC-22"), written there on the human's explicit pick. Reason: step 5 (`open_test.py` gate, `--proof`, `--preflight`, the 11 file seal, records) reads no pilot data and no test case, so committing it before `selection.json` freezes the whole protocol earlier and keeps nothing uncommitted in a shared checkout through the pilot. `selection.json` still lands before the tag, and the seal covers it because `compare_hash_v2()` is first stored at `compare_v2.py --fold val`, after the tag (AC-22).
- **AC-22 Order.** Each step finishes before the next starts: build steps 1, 2, 4 and 5 committed (steps 4 and 5 before the pilot, amended 2026-12-06); the pilot of AC-7; `check_complete_cost.py` on the pilot; `select.py`; `selection.json` committed; the proof run of AC-25; the tag of AC-10; seeds 43 and 44 of the arms of AC-9, with their val evals; `check_complete_cost.py`; `runs.toml` committed; `compare_v2.py --fold val` on that clean tree; the preflight of AC-24; the upload; `open_test.py --open-test` for each new arm run, from the preflighted commit; `compare_v2.py --fold test`; `make_table.py`.
- **AC-23 The test gate.** `open_test.py --run R --fold test --open-test --out results/0010-complete-cost/evals` refuses with exit 2 and reads no test case unless: `prereg-v2` is an ancestor of HEAD; `seal_problems(HEAD)` from `common/evaluation.py` is empty (the `prereg-v1` sealed files are unchanged and the literature gate passes); `git diff --quiet prereg-v2 HEAD -- <SEALED_V2>` holds; `results/0010-complete-cost/compare-val/run.json` has status `ok`, fold `val`, `git_dirty` false, `compare_hash_v2` equal to now, and lists R with a `metrics.csv` sha256 that matches the file; R is a slot of a new arm in `runs.toml`, never E1, E3, E4 or E3b; `compare-val/preflight-v2.json` names HEAD; the current GPU equals the `gpu` of R's val eval; and no finished `<run id>-test` folder exists. An unfinished one resumes as `evaluate.py` does. All failures print under `test gate, nothing read`. Only `seal_problems`, `descends_from_tag` and `is_ancestor` are reused from `common/evaluation.py`; `check_test_gate` and `site_problems` are bound to the `prereg-v1` paths, so the gate is rewritten in `open_test.py`. The eval config is the sealed `experiments/0004-missing-eval/config.toml`, so `config_hash` matches the val eval, and R's val eval sits in the same `--out` folder, because `check_rules` looks beside the test eval. If a session gets a GPU other than the T4, the gate refuses, and the eval is run again in a T4 session; nothing of the refused run is read.
- **AC-24 Preflight.** `compare_v2.py --fold test --preflight` runs every guard of AC-14 and AC-23 that needs no test metric, and only on a pass writes `compare-val/preflight-v2.json` with `status`, `git_commit`, `date`. A refused preflight deletes an older record, unless any new arm `*-test` eval exists, in which case it leaves the record exactly as it is, as spec 0006, AC-34.
- **AC-25 Same scoring as `evaluate.py`.** `open_test.py` scores with `sweep`, `eval_cases`, `prepare_folder`, `metrics_writer`, `source_pins` and `check_rules` from `common/evaluation.py` and writes the same eval folder format. `open_test.py --run R --fold val --proof --out <scratch>` runs the same body on val with no gate and never into `results/0010-complete-cost/evals`. For the E3 seed 42 run, its output matches the `0007-confirmation` val eval on every row: Dice within 0.0001, HD95 within 0.01 mm, `pred_ml` within 0.1 mL. Done on Kaggle before the tag, recorded in `context/progress-tracker.md`. A failure stops the study until explained.
- **AC-26 After the look.** No margin, label, region, pattern or rule changes after the first new test eval. A number that disappoints stays in the thesis. The look is recorded in `context/progress-tracker.md` with date, commit and eval ids.

*Records*

- **AC-27 Records.** `experiments/0010-complete-cost/KAGGLE.md` gives every human step with `--out`, the resume steps, and how the teacher and start checkpoints reach Kaggle. ADR 0002 gets a line for these runs, with planned and used quota. `experiments/AGENTS.md` maps E8, E9 and E3x to `0010-complete-cost`, and `context/project-overview.md` defines them under RQ2. Any new private Kaggle dataset is listed in `data/DATA.md`. `uv run pytest -q` and `uv run ruff check .` pass.
- **AC-28 Memory and time.** A `--quick` run of each arm passes on the laptop. One 200 step E8 measure on the T4 records peak memory and seconds per iteration in `KAGGLE.md`, before the pilot. `KAGGLE.md` runs E8 training in one session and its evals in the next by default, with the resume steps if training is cut, and the teacher checkpoint is attached to every E8 session.
- **AC-29 Shared pieces copied, not imported.** `compare_v2.py` copies `cost_label`, `seeds_agree`, `seeds_within`, `seeds_above`, `seed_word`, `averaged` and `paired` from the sealed `compare_seeds.py`, and the equality test of AC-15 covers drift. A test checks that its `EXPECTED_PROTOCOL_HASH` equals `protocol_hash()` today.

## Decision

**Chosen option**: Option 3: a val only pilot of three remedies at seed 42 (E8, E9, E3x), one winner by a rule fixed in this spec, then 3 seeds and a second preregistered test look for the new arm only, built in a new folder that touches no sealed file.

The pilot costs about 15 h and answers on val which remedy is worth 3 seeds. The control E3x costs little and answers the first question a reviewer will ask about a fine tune: was it just more training?

Settled by this spec, because you asked for the recommended pick at every step (pick, why, runner up). You can override any of them before the tag:

- **Arms in the pilot**: E8, E9 and E3x. Why: E3 and E4 picked their last checkpoint on every seed (best iteration 40000), so they may simply be undertrained, and E3x tests that for about 2.5 h. Runner up: only E8 and E9, which leaves the extra training question open.
- **Pilot first, then 3 seeds of one arm**: about 40 h in total against about 70 h for 3 seeds of two arms. Runner up: all arms at 3 seeds, which doubles the quota for arms that will not be reported.
- **Selection score on val**: mean TC and ET Dice at pattern 1, with an incomplete floor. Why: the cost lives in TC and ET, and on val the E3 minus E1 cost reads `inconclusive` (CI width about 0.03 on 114 subjects), so an equivalence rule on val could not tell the candidates apart. A higher score is a question val can answer. Runner up: the mean of 3 regions at pattern 1, which WT, where nothing is lost, would dilute.
- **Floor of minus 0.015 on incomplete**: the same margin as the cost test, so one number means one thing. Runner up: no worse at all, which seed noise alone would fail half the time.
- **Tie rule, 0.002, cheaper wins**: simpler and cheaper models are the better default when val cannot separate them. Runner up: always the highest score, which would pick a costly arm on noise.
- **Distillation target**: mix the label with the teacher probability, `alpha = 0.5`, inside a batch hook. Why: BCE is linear in its target, so the BCE half is exactly label loss plus distillation loss, and no line of `Trainer.step` changes. Runner up: a separate distillation loss with a temperature, which needs a change to the shared loss code and one more tuned number.
- **Teacher**: E1 of the same seed, frozen, on the complete patch. Runner up: an E1 ensemble of 3 seeds, which leaks other seeds into a seed and triples the teacher cost.
- **Fine tune**: 8000 iterations (a fifth of training), lr 1e-4 (a tenth), warmup 200, complete input only, from E3 `best.pt`. Runner up: 4000 iterations, which may not move the model far enough to measure.
- **No tuning of `alpha` or the fine tune length**: val is the only clean data left, and one pilot per arm keeps it clean. Runner up: a small grid on val, which would spend val on tuning and make the selection less trustworthy.
- **Second test look on the same fold**: the only test data that matches the protocol. The new arms' test numbers are unseen, and selection is val only. Runner up: wait for an external set (BraTS Africa, scope feature 10), which needs its own ADR and an independence check first.
- **No sealed file edits**: a new gate in `open_test.py` and a new compare that imports only `common/`. Why: the `prereg-v1` verdicts, the thesis build and the clean clone reproduce stay valid. Runner up: move `PREREG_TAG` to `prereg-v2` in `common/evaluation.py`, which repins every hash and breaks the old record.
- **The one shared change**: `init_state=None` in `common/training.py`, which is not sealed, with a test that the default path is unchanged. Runner up: copy the training loop into the new folder, which duplicates 500 lines.
- **Selection on one seed**: the pilot is a filter, not a claim; every claim needs 3 seeds on test. Runner up: pilot at 3 seeds, which triples the pilot.
- **E numbers**: E8, E9, and E3x for the control, since E5 to E7 are the planned extensions. Runner up: E3c, which reads like a third E3 variant of exposure.
- **Research question**: RQ2, as a sub question on the complete input cost. Runner up: a new RQ5, which the proposal would have to add.
- **Cross check**: a fresh model cross check of this spec, as the GA tier recommends.

**Implementation skills**: `pytorch-patterns` (`affaan-m/ecc`, `.claude/skills/pytorch-patterns/`) · `scipy-best-practices` (`mindrally/skills`, `.claude/skills/scipy-best-practices/`) · `python-testing-patterns` (`wshobson/agents`, `.claude/skills/python-testing-patterns/`)

## Feature design

**Data model sketch**: nothing new is committed except configs, scripts, `runs.toml` and `selection.json`. `results/*` and `writing/tables/` stay ignored by git.

| Item | Fields | Notes |
|---|---|---|
| `e8.toml`, `e9.toml`, `e3x.toml` | as AC-1 | `[distill]` and `[finetune]` are read only by `0010-complete-cost/train.py` |
| `source.json` (per run) | `arm`, `role`, `run_id`, `run_path`, `best_sha256` | written before the first step |
| `runs.toml` | `[e1]`, `[e3]` (copied), `[e8]`, `[e9]`, `[e3x]` with `seed42..44`, `[replaced]` | empty slots for arms that did not go on |
| `selection.json` | per arm `complete_tcet`, `incomplete`, `eval_id`, `metrics_sha256`; `e1`, `e3` the same; `eligible`, `chosen`, `code_commit` | the committed copy in the experiment folder is the one `compare_v2.py` reads |
| `summary.csv` | the columns of spec 0006, with `family` `H5`, `H6`, `H7`, `H8`, `descriptive` | `arm` column added |
| `per_seed.csv` | `seed`, `metric`, `region`, `level`, `comparison`, `mean_diff`, `median_diff` | `seed` is `42`, `43`, `44`, or `43+44` (AC-9); no p values |
| `run.json` (compare) | `compare_id`, `status`, `fold`, `n_cases`, `arm`, all run ids, `eval_commits`, `eval_sha256`, `seeds`, `alpha`, `equiv_margin`, `compare_hash_v2`, `protocol_hash`, `splits_sha256`, `prereg_tag` (`prereg-v2`), `git_commit`, `git_dirty` | written last |
| `preflight-v2.json` | `status`, `git_commit`, `date` | in `compare-val/` |

**State transitions**: spec frozen → steps 1, 2, 4 and 5 built → pilot (3 runs, 3 val evals) → `select.py` → `selection.json` committed → proof run → `prereg-v2` tagged → seeds 43 and 44 → val evals → val compare → preflight → new arm test evals → test compare → tables. If `select.py` says `none`, the path ends after it. Nothing goes back after the first new test eval.

**Interface surface** (commands, no web API):

| Command | Key inputs | Key outputs | Key errors |
|---|---|---|---|
| `0010-complete-cost/train.py` | `--config`, `--seed`, `--out`, `--quick`, `--resume` | a run folder with `source.json` | exit 2 on a missing or mismatched source |
| `0004-missing-eval/evaluate.py --fold val` | unchanged | a val eval | unchanged |
| `select.py` | `--runs runs.toml`, `--evals` | `selection.json` | exit 2 if a pilot eval is missing or fails `check_rules` |
| `check_complete_cost.py` | `--runs runs.toml` | PASS, or each failure | exit 1 |
| `compare_v2.py` | `--runs`, `--fold val\|test`, `--evals`, `--preflight`, `--rerun-reason` | AC-19 outputs | exit 2 on a failed guard |
| `open_test.py` | `--run`, `--fold test --open-test`, or `--fold val --proof` | a test eval, or a proof folder | exit 2, nothing read |
| `make_table.py` | `--compare <dir>` | tables | exit 1 if not `ok` |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| E8 training | teacher weights | E1 `best.pt` of the same seed, path from `0007-confirmation/runs.toml` |
| E8 training | `alpha` | `[distill]` in `e8.toml` |
| E9, E3x training | start weights | E3 `best.pt` of the same seed, same manifest |
| E9, E3x training | iterations, lr, warmup | `[train]` in their toml |
| Selection | E1 and E3 seed 42 val scores | `results/0007-confirmation/evals/<run id>-val/metrics.csv` |
| Selection | floor and tie widths | constants `FLOOR = 0.015`, `TIE = 0.002` in `select.py` |
| Comparison | the arm X | `chosen` in the committed `experiments/0010-complete-cost/selection.json` (AC-14) |
| Comparison | the `43+44` rows | seeds 43 and 44 of each arm, averaged per subject (AC-9) |
| Comparison | margin | constant `EQUIV_MARGIN = 0.015` in `compare_v2.py` |
| Comparison | comparator evals | `0007-confirmation/evals/`, by run id from `runs.toml` |
| Guards | expected `protocol_hash` | `EXPECTED_PROTOCOL_HASH`, read from `0007-confirmation/compare_seeds.py` as text by a test, copied as a constant into `compare_v2.py` |
| Gate | tag name | constant `PREREG_V2 = "prereg-v2"` in `open_test.py` |
| Gate | sealed sets | `SEALED_FILES` (imported) and `SEALED_V2`, the 11 files of AC-12 in that order |
| Gate | expected GPU | `gpu` in R's val eval `run.json` |
| Gate | preflighted commit | `compare-val/preflight-v2.json` |
| Statistics | `alpha`, resamples, bootstrap seed | the eval folder `config.toml`, equal across evals by AC-14 |

**Key invariants**:
- No file in `SEALED_FILES` differs from `prereg-v1` in any commit of this feature.
- E8 sees the same patches and drop patterns as E3 at the same seed. E9 and E3x differ only in `[strategy]`.
- The selection rule is in git before any pilot val number is read, and the test fold is read for a new arm only after AC-22 holds.
- One subject counts once in each test. A claim needs all 3 seeds.

**Security model**: no MRI, mask or derived image in git. `selection.json`, run ids, hashes and CSVs hold no patient image. Kaggle datasets stay private. The tag exposes code and protocol only.

**Critical test scenarios**:
- Happy path: toy evals for E1, E3 and one arm at 3 seeds give the H5 to H7 lines, byte identical twice, verifies **AC-15**, **AC-16**, **AC-19**.
- Same draws: `distill_hook` and `dropout_hook` on one `rng` state give the same ids and image, verifies **AC-2**.
- Unchanged default: `train()` without `init_state` gives the same first steps as before, verifies **AC-3**.
- Selection: toy pilots give each outcome (one eligible, two in a tie, none, one below the floor), verifies **AC-8**.
- Equal to the old compare: E3 minus E1 on a toy table matches `compare_seeds.py`, verifies **AC-15**.
- Gate: no tag, a moved v1 or v2 sealed file, no preflight, a comparator run id, another GPU, each refused before any case is read, verifies **AC-11**, **AC-23**.
- Provenance: a `source.json` whose sha256 no longer matches is refused, verifies **AC-4**, **AC-5**.
- Seed split: a passing averaged H5 with one seed outside the margin reads `split`, verifies **AC-16**.
- Choice of X: a missing `selection.json`, `chosen: none`, or an unknown arm gives exit 2 and no output; a filled seed 43 slot of an arm that did not go on is refused, verifies **AC-9**, **AC-14**.
- Late seeds row: toy evals where seeds 43 and 44 differ from seed 42 give a `43+44` row equal to the mean of those two seeds only, verifies **AC-9**.
- Seal coverage: `SEALED_V2` equals the 11 file tuple of AC-12, and a one byte change to `check_complete_cost.py`, `check_baseline.py`, either base toml or `selection.json` moves `compare_hash_v2`, and the gate refuses an edited `selection.json` after the tag, verifies **AC-12**.

## Build plan

Tracer Bullet: a thin thread from a quick distillation run to a selection file on toy evals first, so the human can start the pilot early, then the second look path.

1. Thin thread, training (copy of `0003-baseline/train.py`): `init_state` in `common/training.py`, `hooks.py`, `train.py`, the three tomls, `source.json`, quick runs of all three arms, tests of same draws, soft label and unchanged default, satisfies **AC-1** to **AC-4**, **AC-28** (quick part)
2. Thin thread, selection: `select.py` with toy tests, `check_complete_cost.py`, `runs.toml`, `KAGGLE.md` pilot steps and the T4 memory measure, the `tests/test_experiment_scripts.py` entry, satisfies **AC-5** to **AC-8**, **AC-13**, **AC-27** (pilot part), **AC-28**
3. Human: the pilot runs and val evals, `check_complete_cost.py`, then `select.py`, `selection.json` committed, satisfies **AC-7**, **AC-8**. Runs after step 4 (AC-21, 2026-12-06).
4. Comparison, built 2026-12-06 in `201b43c`, before step 3 (AC-21): `compare_v2.py` with guards, X from the committed `selection.json`, averaging, H5 to H8, descriptive, `43+44` and router rows, the equality test against `compare_seeds.py`, `make_table.py`, satisfies **AC-9**, **AC-14** to **AC-20**
5. Second look path, built before step 3 (AC-21, 2026-12-06): `open_test.py` with the gate, `--proof`, `SEALED_V2` extended to the 11 files of AC-12 (adds `check_complete_cost.py`, `0003-baseline/check_baseline.py`, `0005-strategies/e3.toml`, `0003-baseline/config.toml`, `selection.json`) with a test that pins the tuple and its order, `compare_hash_v2`, `--preflight`, the no sealed change test, `KAGGLE.md` complete, ADR 0002 and records, satisfies **AC-11**, **AC-12**, **AC-21** to **AC-25**, **AC-27**, **AC-29**
6. Human: the proof run, then the tag and Release, satisfies **AC-10**, **AC-25**
7. Human: seeds 43 and 44, val evals, checks, val compare, preflight, test evals, test compare, tables, satisfies **AC-9**, **AC-22**, **AC-24**, **AC-26**

## Kaggle budget

Projection from the 0.62 s per iteration of the confirmation runs, not a measurement. E8 adds a teacher forward pass, guessed at plus 30%, which AC-28 measures.

| Step | Each | Count | Total |
|---|---|---|---|
| Pilot E8: train 40000 and val eval | about 10 h | 1 | about 10 h |
| Pilot E9 and E3x: train 8000 and val eval | about 2.5 h | 2 | about 5 h |
| Proof run of `open_test.py` on val | about 1.1 h | 1 | about 1 h |
| If E8 wins: seeds 43, 44, then 3 test sweeps | 10 h, 2.1 h | 2, 3 | about 26 h |
| If E9 wins: E9 and E3x at seeds 43, 44, then 6 test sweeps | 2.5 h, 2.1 h | 4, 6 | about 23 h |
| If E3x wins: seeds 43, 44, then 3 test sweeps | 2.5 h, 2.1 h | 2, 3 | about 11 h |
| **Total** | | | **about 28 h to 42 h, plan 2 weeks at 30 h a week** |

## Consequences

**Positive**:
- The paper can offer a remedy, or a clear negative, for the cost it found.
- The control E3x separates a real fix from extra training time.
- The `prereg-v1` record, its verdicts and the thesis build stay untouched.

**Negative / tradeoffs**:
- The test fold is used a second time. Its E1, E3, E4 and E3b numbers were seen, and they motivated this study. The new arms' numbers are unseen and selection uses val only, but a reviewer may still count this as a second look at a known fold. The tag message and the thesis say so.
- On val the cost is weaker than on test (E3 minus E1 at TC about minus 0.009 against minus 0.025), so the pilot may pick an arm that removes a cost val barely shows.
- Selection rests on one seed. A lucky seed can win the pilot, and the winner's seed 42 then carries a small selection bias into test, which the seeds 43 and 44 row exposes.
- `best.pt` and the selection score both look at complete input on val, so the pilot scores are optimistic, and E8 has 10 chances against 8 for the fine tunes.
- H6 and H7 compare with E3, whose test numbers are known, so their direction is partly predictable.
- E9 and E3x train 48000 iterations against 40000 for E1, and E8 uses the E1 teacher's training too. The thesis reports the compute of each arm.
- `alpha`, the fine tune length and lr are fixed, not tuned, so a negative result does not rule out a tuned version.
- `open_test.py` duplicates about 100 lines of `evaluate.py`, because that file is sealed. AC-25 guards against drift.
- The router reference already removes the cost with two models and no training. A single model remedy must be argued as one model to ship, not as the only fix.

**Neutral**:
- Three new E labels, and one more table family.

## Follow-up

- [ ] Before the tag, the human confirms whether the private dataset `brats-confirmation-test` holds the E1 and E3 `best.pt` files of all 3 seeds. If not, a new private dataset is made and listed in `data/DATA.md` (AC-27).
- [ ] Add Shen and Gao 2019 (review note 3.28) and CCSD, Xie et al. 2026 (review note 3.35), to `writing/refs.bib` with verification, since both keep complete input in every step and are the closest related work for this remedy.
- [ ] Update RQ2 wording in `context/project-overview.md` and the proposal for the remedy sub question.
- [ ] After the look, update the thesis results and discussion chapters with the H5 to H8 lines and the router row.

## Rationale

Reasoning and options: see [rationale.md](rationale.md).
