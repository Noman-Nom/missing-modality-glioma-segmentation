# Scope: Segmenting Gliomas When Sequences Are Missing: A Controlled Comparison of Training Strategies for Incomplete Multimodal MRI

Train a compact 3D U-Net on BraTS 2023 GLI, measure the drop under all missing-modality patterns, compare simple robustness strategies, and optionally study label efficiency.

**Build approach:** Tracer Bullet.
**Workflow:** Beta (after `/develop`: `/check verify`, then `/test`). Features that turn into thesis claims carry `· GA` and also get a fresh model `/check review` and `/document`.

_These are recommendations to keep your build orderly, not requirements. Skip anything that does not fit. You decide when a feature is `done`._

## At a glance

| #  | Feature                                              | Phase      | Status  |
| -- | ---------------------------------------------------- | ---------- | ------- |
| A  | Repo, environment, AI setup                          | Foundation | done    |
| 0  | Dataset inventory and visualisation (E0)             | Slice 1    | in-progress |
| 1  | Literature map and verified citations                | Slice 1    | planned |
| 2  | Tracer bullet: tiny end to end                       | Slice 1    | done    |
| 13 | Tracer review fixes                                  | Slice 2    | done    |
| 3  | Subject-level split and leakage test                 | Slice 2    | done    |
| 4  | Preprocessing, label and channel mapping tests       | Slice 2    | in-progress |
| 5  | Compact 3D U-Net baseline, GPU memory test (E1)      | Slice 3    | done |
| 6  | Missing-modality evaluation, 15 patterns (E2)        | Slice 3    | done |
| 7  | Modality dropout (E3) and presence indicator (E4)    | Slice 4    | in-progress |
| 14 | Confirmation study: 3 seeds, cost test, E3b, test    | Slice 4    | done |
| 15 | Remove the complete input cost (prereg-v2)           | Slice 4    | in-progress |
| 8  | Reduced-label study (E5), optional                   | Slice 5    | planned |
| 9  | Self-supervised pilot (E6), optional                 | Slice 5    | planned |
| 10 | Cross-dataset evaluation (E7), only if independent   | Slice 5    | planned |
| 11 | Error analysis and statistics                        | Slice 6    | done        |
| 12 | Thesis writing and reproducibility package           | Slice 6    | done        |

Priority if time is short: 0 to 7 and 11, 12. Features 8 to 10 are extensions.

## Foundation

### A. Repo, environment, AI setup (done)
Rules, skills, docs layout, pre-commit hook, uv environment (ADR 0001).

## Slice 1: Data, literature, tracer

### 0. Dataset inventory and visualisation (E0) (in-progress)
Know exactly what is in BraTS 2023 GLI (and MSD Task01) before any model sees it, and use it only under its terms.
Done when: the audit runs on every case, `data/DATA.md` records counts, hashes, licence and the odd cases, and the MSD overlap with BraTS is known.
Code in `experiments/0000-data-audit/`.

- [x] Audit run on all 1470 BraTS cases, findings in `data/DATA.md`
- [ ] Human fills sha256, download date, licence and ethics status in `data/DATA.md`
- [ ] Look at the 4 FLAIR cases with a low brain mask Dice and decide keep or flag
- [ ] Audit MSD Task01 and check its case overlap with BraTS: /develop dataset inventory

### 1. Literature map and verified citations (planned)
Map the missing modality literature and confirm the gap the thesis fills. Every citation verified against its source.
Done when: each `refs.bib` entry has a note in `docs/literature/` and is marked verified in `docs/literature/index.md`, and the gap is stated with sources.

- [ ] Build it: /develop literature map

### 2. Tracer bullet: tiny end to end (done)

One thin run from raw BraTS files to a LaTeX table, through data, model, evaluation and writing. Spec: [0001](../../specs/thesis/0001-tracer-bullet/index.md).
Code in `experiments/common/`, `experiments/0002-tracer-bullet/`, `writing/tracer/`.
Done when: `check_tracer.py` passes on the human's full run and `tracer.pdf` builds from the generated table.

- [x] Design it (spec)
- [x] Build it: /develop tracer bullet
  - [x] Shared code in `experiments/common/` (seed, run log, data mapping, preprocessing, missing patterns, metrics) with fast tests (AC-1, AC-2, AC-3, AC-4, AC-8, AC-9, AC-10)
  - [x] Thin thread: `train.py`, `evaluate.py`, `make_table.py`, `writing/tracer/tracer.tex`, one `--quick` run end to end (AC-7, AC-12)
  - [x] Thicken: failure handling, `check_tracer.py`, failure tests (AC-11, AC-13, AC-14)
  - [x] Human full run, numbers recorded in docs (AC-5, AC-6, AC-14)
- [x] Verify it: /check verify tracer bullet
- [x] Test it: /test tracer bullet

## Slice 2: Clean foundations for E1

### 13. Tracer review fixes (done)
Fix what the fresh model review found before every later experiment builds on `experiments/common/`. Findings: `docs/reviews/2026-10-25-feat-tracer-bullet.md`. Spec: [0002](../../specs/thesis/0002-tracer-review-fixes/index.md). Also closes feature 3.
Done when: the audit and split scripts run in the locked environment, `uv run ruff check .` is clean, `evaluate.py` and `train.py` agree on which checkpoint counts, unknown label values raise an error, and one E number to folder mapping is used in every doc.
Code in `experiments/common/`, `experiments/0000-data-audit/`, `experiments/0001-splits/`, `experiments/0002-tracer-bullet/`, `tests/test_splits.py`.

- [x] Design it (spec): /architect tracer review fixes
- [x] Build it: /develop tracer review fixes
  - [x] Locked env and splits: pandas, import guards, `--compare`, `tests/test_splits.py`, human split check (AC-1, AC-2, AC-10, AC-11)
  - [x] Lint clean: `EXE002` ignore, fix the rest (AC-3)
  - [x] Strict shared code: label check, BraTS ID regex, model and docstring cleanups (AC-6, AC-7, AC-14)
  - [x] Tracer pipeline: `last.pt` only, legacy key in `check_tracer`, config hash check, `failed` status, run id suffix, split empty columns (AC-4, AC-4b, AC-5, AC-8, AC-9, AC-12)
  - [x] Docs: E number table, spec 0001 amendment, whats-built and progress tracker (AC-13, AC-15)
- [x] Verify it: /check verify tracer review fixes
- [x] Test it: /test tracer review fixes

### 3. Subject-level split and leakage test (done)
The fixed subject level split already exists (seed 42, 791 / 114 / 228 subjects). What is left is a real pytest check, not only a script.
Done when: a fast pytest test proves no subject is in two folds and every case appears once, without needing the gitignored `results/` folder.
Code in `experiments/0001-splits/`, `data/splits/splits.csv`.

- [x] Split written and `check_splits.py` passes
- [x] Leakage test in `tests/`: built under feature 13 (spec [0002](../../specs/thesis/0002-tracer-review-fixes/index.md), AC-11)

### 4. Preprocessing, label and channel mapping tests (in-progress)
BraTS 2023 GLI mapping, channel order and normalisation are tested (spec 0001). MSD Task01 has its own mapping and needs its own tests.
Done when: both datasets have an explicit label and channel mapping, each checked by a test on a real case.
Code in `experiments/common/data.py`.

- [x] BraTS 2023 GLI label, channel and normalisation tests (spec 0001)
- [ ] MSD Task01 mapping and tests: /develop label and channel mapping

## Slice 3: Baseline and the missing modality drop

### 5. Compact 3D U-Net baseline, GPU memory test (E1) (done)
The complete input baseline every strategy is compared against, trained on the full train fold within 4 GB. Spec: [0003](../../specs/thesis/0003-complete-input-baseline/index.md).
Done when: the baseline trains on the train fold, picks its checkpoint on val only, fits in 4 GB with the peak logged, and its check passes.
Code in `experiments/common/` (`cache.py`, `training.py`, `data.py`), `experiments/0003-baseline/`.

- [x] Design it (spec): /architect compact 3D U-Net baseline
- [x] Build it: /develop E1 complete-input baseline
  - [x] Thin thread: `fold_cases()`, float16 cache and `preprocess.py`, minimal shared loop, `train.py`, `evaluate.py`, `make_table.py`, quick run on synthetic cases (AC-1, AC-2, AC-3, AC-4, AC-10, AC-13, AC-14, AC-17)
  - [x] Thicken: warmup and cosine lr, val with patterns and selection, write order, augmentation (AC-5, AC-7, AC-8)
  - [x] Robustness and checks: full state resume, failures, `--verify`, `memory_test.py`, `check_baseline.py`, determinism tests, docs (AC-6, AC-9, AC-11, AC-12, AC-15, AC-16, AC-18)
  - [x] Human runs: preprocess, verify, memory test, full training, evaluate, table, check (AC-2, AC-6, AC-7, AC-8, AC-9, AC-13, AC-16). First Kaggle run 2026-11-03 failed at iteration 669 (non finite loss); the rerun after the stability fix failed the same way, diagnosed as fp16 overflow; the third run in float32 (2026-11-03, `20261103-023817-f9b3afb6`) passed `check_baseline.py`
  - [x] Stability fix (build plan step 8, from spec update 2026-11-03): gradient clip at 12, `grad_norm` column, `failure` diagnostics, tests (AC-7, AC-10, AC-12, AC-18)
  - [x] float32 (build plan step 9, from spec update 2026-11-03): `amp = false`, 9 h memory test gate, gated Kaggle cell 4, `amp` check in `check_baseline.py`, tests (AC-6, AC-7, AC-16, AC-18)
- [x] Verify it: /check verify E1 complete-input baseline
- [x] Test it: /test E1 complete-input baseline

### 6. Missing-modality evaluation, 15 patterns (E2) · GA (done)
Measure how the baseline degrades under every one of the 15 non empty modality subsets (RQ1). Spec: [0004](../../specs/thesis/0004-missing-modality-evaluation/index.md).
Done when: every pattern is scored per region (Dice, HD95) on the same val subjects, the test path is proven on synthetic cases with the real test fold still sealed, the protocol is fixed before any test fold number is seen, and the tables come from a script.
Code in `experiments/common/` (`evaluation.py`, `stats.py`), `experiments/0004-missing-eval/`.

- [x] Design it (spec): /architect missing modality evaluation
- [x] Build it: /develop E2 missing modality evaluation
  - [x] Thin thread: `common/evaluation.py`, `evaluate.py`, Wilcoxon and Holm, Dice table, quick run on synthetic cases (AC-1, AC-2, AC-3, AC-4, AC-15)
  - [x] Robust sweep: run record, one finished run rule, resume, test gate proven on synthetic cases (AC-5, AC-6, AC-7, AC-8, AC-10)
  - [x] Full statistics and outputs: HD95, Friedman, marginal, bootstrap, verdict, tables, heatmap, `check_eval.py` with the tie out (AC-9, AC-11, AC-12, AC-13, AC-14, AC-16)
  - [x] Analysis guards: `analyse.py` refuses a status that is not `ok` and a case count that differs from `n_cases`, toy fixtures, star follows `alpha` (AC-12, AC-14)
  - [x] Records: `KAGGLE.md`, ADR 0002, `data/DATA.md`, `experiments/AGENTS.md`, scope rewording (AC-17, AC-19)
  - [x] Review fixes: test fold case set, resume on `device` and `gpu`, star caption, table guards, sealed `predict()` (AC-5, AC-14, AC-16, AC-20)
  - [x] Human run: val sweep on the Kaggle T4, analyse, tables, check (AC-18)
- [x] Verify it: /check verify E2 missing modality evaluation
- [x] Test it: /test E2 missing modality evaluation
- [x] Review it (fresh model): /check review E2 missing modality evaluation
- [x] Document it: /document E2 missing modality evaluation

## Slice 4: Strategies

### 7. Modality dropout (E3) and presence indicator (E4) · GA (in-progress)
Compare simple robustness strategies against zero fill, on the same subjects, splits, metrics and seeds (RQ2). Spec: [0005](../../specs/thesis/0005-modality-dropout-presence-indicator/index.md). Code in `experiments/common/strategies.py`, `experiments/0005-strategies/`.
Done when: each strategy is trained and evaluated on all 15 patterns, any claimed benefit rests on a paired comparison, and the single joint test opening of E1, E3 and E4 has run (this feature owns it, through the sealed test path of E2).

- [x] Design it (spec): /architect modality dropout and presence indicator
- [ ] Build it: /develop E3 and E4 strategies
  - [x] Strategies on the one path: hooks, `PresenceUNet`, `e3.toml`, `e4.toml`, the seal test (AC-1 to AC-11)
  - [x] Comparison: `compare.py`, H2 verdict, tables (AC-15 to AC-19)
  - [x] Checks and records: `check_strategy.py`, `KAGGLE.md`, ADR 0002, `data/DATA.md`, spec notes (AC-12, AC-14, AC-22, AC-23)
  - [ ] Human run: E3 and E4 on the Kaggle T4, val evals, val comparison (AC-13)
  - [ ] Human run: the joint test opening of E1, E3 and E4 (AC-20, AC-21)
- [ ] Verify it: /check verify E3 and E4 strategies
- [x] Test it: /test E3 and E4 strategies
- [x] Review it (fresh model): /check review E3 and E4 strategies
- [ ] Document it: /document E3 and E4 strategies

### 14. Confirmation study: 3 seeds, complete input cost test, E3b, sealed test opening · GA (done)
from spec 0006. Confirm the strategy comparison at full resolution on 3 seeds, test whether dropout costs accuracy on complete input, and open the test once for all 12 models (RQ1, RQ2). Takes over the joint test opening from feature 7. Spec: [0006](../../specs/thesis/0006-multi-seed-confirmation/index.md). Code in `experiments/0007-confirmation/`.
Done when: `prereg-v1` is public, all 12 models pass their checks, the literature gate passes, and the single test opening has run with its verdict.

- [x] Design it (spec): /architect confirmation study
- [x] Build it: /develop confirmation study
  - [x] E3b arm and thin thread: draw, hook, config, seal of old draws, averaged H2 lines on toy folders (AC-2 to AC-4, AC-9 to AC-11, AC-13)
  - [x] Cost test, exposure test, volume, rescore proof, outputs and tables (AC-7, AC-12, AC-14 to AC-18, AC-24, AC-26, AC-29)
  - [x] Test path: gate at the opening, sealed files, amendment path, spec 0005 retired, RQ1 steps (AC-19 to AC-22, AC-27, AC-28, AC-30, AC-31)
  - [x] Review fixes: seed rule with `split`, seal and commit tie at the opening, val compare record, GPU check, wider seal, repin (AC-10, AC-20, AC-24, AC-25, AC-27 to AC-29, AC-32 to AC-37)
  - [x] Keep `preflight.json` once a test eval exists, and restore it at step 7 (AC-34)
  - [x] Checks and records, then the tag and Release (AC-1, AC-5, AC-6, AC-8, AC-23, AC-25)
  - [x] Human runs: 9 new trainings, 12 val evals, val compare, gate, test opening (opening done 2026-12-02, all 12 test evals PASS, step 7 run)
- [x] Verify it: /check verify confirmation study
- [x] Test it: /test confirmation study
- [x] Review it (fresh model): /check review confirmation study
- [x] Document it: /document confirmation study

### 15. Remove the complete input cost (prereg-v2) · GA (in-progress)
Find a training strategy that keeps the missing sequence robustness of E3 and E4 but no longer loses Dice when all 4 sequences are present. On the prereg-v1 test set E3 and E4 lose about 0.020 to 0.026 Dice on TC and ET with complete input (WT is equivalent), and E3b did not fix it (RQ2). Candidates: distillation from E1 on complete inputs, or a complete input fine tune after dropout training. The test set is already opened, so selection uses val only, and a `prereg-v2` is published before any test look. 3 seeds, Kaggle T4. Spec: [0009](../../specs/thesis/0009-complete-input-cost/index.md). Code in `experiments/0010-complete-cost/`.
Done when: `prereg-v2` is public before any test look, the chosen strategy is trained on 3 seeds and picked on val only, and a paired comparison on the complete input pattern and the 15 patterns says whether the cost is gone, with the verdict recorded either way.

- [x] Design it (spec): /architect remove the complete input cost
- [ ] Build it: /develop remove the complete input cost
  - [x] Training thread: `init_state`, distillation hook, `train.py`, the E8, E9 and E3x configs, `source.json`, quick runs (AC-1 to AC-4, AC-28)
  - [x] Selection thread: `select.py`, `check_complete_cost.py`, `runs.toml`, pilot steps in `KAGGLE.md` (AC-5 to AC-8, AC-13)
  - [ ] Human run: the seed 42 pilot and `selection.json` (AC-7, AC-8)
  - [x] Second look path: `compare_v2.py`, `open_test.py` gate and proof, tables, records (AC-9, AC-11, AC-12, AC-14 to AC-25, AC-27, AC-29)
  - [ ] Human runs: proof, `prereg-v2` tag, seeds 43 and 44, val compare, preflight, test look (AC-10, AC-22, AC-24, AC-26)
- [ ] Verify it: /check verify remove the complete input cost
- [ ] Test it: /test remove the complete input cost
- [ ] Review it (fresh model): /check review remove the complete input cost
- [ ] Document it: /document remove the complete input cost

## Slice 5: Extensions (optional)

### 8. Reduced-label study (E5), optional · needs a decision (planned)
Train with fewer labelled subjects and see how fast performance falls (RQ3).
Done when: fixed label fractions drawn from the train fold only, each trained and scored on the same evaluation set.

- [ ] Design it (spec): /architect reduced label study

### 9. Self-supervised pilot (E6), optional · needs a decision (planned)
A small pilot: does self supervised pretraining help at low label fractions (RQ3)?
Done when: a pretrained and a scratch model are compared at the same label fractions within the 4 GB budget.

- [ ] Design it (spec): /architect self supervised pilot

### 10. Cross-dataset evaluation (E7), only if independent · needs a decision (planned)
Test transfer to a second dataset, only if its independence from the training data is shown in `data/DATA.md` (RQ4).
Done when: independence is documented, or the feature is dropped with the reason recorded.

- [ ] Design it (spec): /architect cross dataset evaluation

## Slice 6: Analysis and thesis

### 11. Error analysis and statistics · GA (done)
Paired statistics and error analysis behind every comparison in the thesis. Spec: [0007](../../specs/thesis/0007-error-analysis/index.md). Code in `experiments/0008-error-analysis/` (descriptive, exploratory, on the locked confirmation outputs).
Done when: each claimed difference has a paired test with its method stated, and failure cases are shown per pattern and region.

- [x] Design it (spec): /architect error analysis and statistics
- [x] Build it: /develop error analysis and statistics
  - [x] Thin thread on val: inputs and hash checks, seed averaging, `cutpoints.json`, size strata, `run.json`, one table (AC-1 to AC-4, AC-7, AC-13 to AC-15, AC-17)
  - [x] Widen: failure rates, empty truth, disagreement, worst subjects and summary, the count invariant (AC-6, AC-8 to AC-11)
  - [x] Claim map, all tables, figure CSVs and pgfplots files (AC-12, AC-16)
  - [x] Test guard, check script, toy truth and seal tests, `experiments/AGENTS.md` row (AC-5, AC-14, AC-18, AC-19)
  - [x] Real runs: val, commit `cutpoints.json` and the *Frozen cut points*, then test once, checks and tables (AC-4, AC-5, AC-18)
- [x] Verify it: /check verify error analysis and statistics
- [x] Test it: /test error analysis and statistics
- [x] Review it (fresh model): /check review error analysis and statistics
- [x] Document it: /document error analysis and statistics

### 12. Thesis writing and reproducibility package (done)
The thesis chapters, each mapped to RQs, plus a package that rebuilds every number from scripts. Spec: [0008](../../specs/thesis/0008-thesis-writing-reproducibility/index.md). Code in `experiments/0009-thesis-build/`, thesis in `writing/thesis/`. Generated tables and figures stay gitignored (decided 2026-12-05). Open: university template (ask the supervisor).
Done when: the thesis builds from generated tables and figures, and a clean checkout reproduces them.

- [x] Design it (spec): /architect thesis writing and reproducibility
- [x] Build it: /develop thesis writing and reproducibility
  - [x] Thin thread: manifest, build, one table and one number, draft and final LaTeX, minimal check (AC-1 to AC-3, AC-6 to AC-8, AC-13)
  - [x] Full manifest and the results archive, pack and unpack (AC-1, AC-2, AC-4, AC-5)
  - [x] Full check, final mode, chapter skeleton, Russian abstract slot (AC-9, AC-10, AC-13, AC-14)
  - [x] CI draft build, ignores, records and the clean clone run (AC-11, AC-12; run by Claude at the human's request 2026-12-05)
- [x] Verify it: /check verify thesis writing and reproducibility
- [x] Test it: /test thesis writing and reproducibility
