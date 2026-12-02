# 0007. Error analysis: where and why the models fail, descriptive and exploratory, on the locked confirmation outputs

**Date**: 2026-12-02
**Status**: In Progress

## Summary

The confirmation study (spec 0006) already decided every claim with a paired test. This spec adds the error analysis that explains those verdicts: tumour size bins, failure rates per pattern, cases with empty truth, Dice and HD95 disagreement, and the worst subjects. Everything is descriptive (means, counts and bootstrap intervals, never a new p value) and labelled exploratory, because val and test have both been seen. Cut points come from val, are frozen in a committed file, and are reused unchanged on test. Nothing sealed by spec 0006 changes.

## Requirements

**User stories**:
- As the researcher, I want to see where each arm fails (size, pattern, region), so that the Results chapter can explain why dropout costs accuracy in TC and ET at complete input but not in WT.
- As the researcher, I want one table that ties every H line to its RQ, test and verdict, so that each claim in the thesis has its method stated.
- As a reviewer, I want every cut point fixed on val before the test run, so that no number was tuned on test.

**Acceptance criteria**:
- **AC-1 Inputs.** `error_analysis.py --fold <val|test>` reads `results/0007-confirmation/compare-<fold>/run.json` (status `ok`). For each of its 12 `run_ids`, taken by key (`e1_seed42` to `e3b_seed44`, never by a folder glob), it reads `results/0007-confirmation/evals/<run_id>-<fold>/metrics.csv` with `subject` and `case` read as text. Each eval must satisfy all of these: the `sha256` of `metrics.csv` equals `eval_sha256`; the eval's own `run.json` has status `ok`; there are exactly `n_cases` subjects × 15 patterns × 3 regions rows; `pattern_id` covers 1 to 15; `region` is only WT, TC and ET; each (subject, region, pattern) appears once; `dice` and `hd95_mm` have no NaN; `gt_empty` and `pred_empty` read as booleans, True or False on every row (AC-6 and AC-9 count from these flags, so a text or blank value would miscount); and the subject set is the same in all 12 evals. Any failure exits 1 and writes nothing.
- **AC-2 Seed averaging.** The join key is (`subject`, `region`, `pattern_id`). Per (arm, subject, region, pattern), `dice` and `hd95_mm` are the mean over seeds 42, 43 and 44, as in spec 0006 AC-11 (HD95 keeps the 373.13 mm empty rule inside the mean). Within each eval, `true_ml` and `gt_empty` must be the same across all 15 patterns of a (subject, region). Across all 12 evals they must be identical too, with `true_ml` equal within 1e-6. Otherwise the run exits 1.
- **AC-3 Levels.** `complete` is pattern 1. `incomplete` is, per subject, the mean of the seed averaged values over patterns 2 to 15.
- **AC-4 Cut points on val.** `--fold val` computes, per region, from one value per subject at pattern 1, over subjects with `gt_empty` false: `size_t1_ml` and `size_t2_ml` as `pandas.Series.quantile([1/3, 2/3])` (linear) of `true_ml`, and `hd95_p90_mm` as `quantile(0.9)` of E1 seed averaged `hd95_mm` at `complete`, keeping the 373.13 mm cases. If a region has fewer than 3 such subjects, or `size_t1_ml == size_t2_ml`, the run exits 1. It writes `experiments/0008-error-analysis/cutpoints.json` with the per region numbers as JSON numbers in full precision (Python `repr`, no rounding), the val `compare_hash`, the 12 val `eval_sha256`, and `git_commit` (information only). **Equal cut points** means: the same per region numbers exactly after a JSON round trip, the same `compare_hash`, and the same 12 `eval_sha256`. `git_commit` is never compared. If the file exists and is not equal, the run exits 1 and leaves it unchanged. If it is equal, the run goes on.
- **AC-5 Freeze before test.** `--fold test` exits 1 unless `cutpoints.json`: exists; is tracked by git (`git ls-files --error-unmatch`); has no uncommitted or staged change (`git diff --quiet HEAD -- <file>`); and gives **equal cut points** (AC-4) against a fresh computation from `compare-val`. The test run never writes `cutpoints.json`. The test `run.json` records `cutpoints_sha256`.
- **AC-6 Every case in exactly one place.** Per (arm, region, pattern), the subjects with `gt_empty` false go to `size_strata`, `failure_rates`, `disagreement` and `worst`. Those with `gt_empty` true go only to `empty_truth`. `n` in `failure_rates` plus `n_empty` in `empty_truth` equals `n_cases` for every (arm, region, pattern), where a missing `empty_truth` row counts as `n_empty` 0. No case is dropped.
- **AC-7 Size strata.** Bins per region: `small` is `true_ml <= size_t1_ml`, `medium` is `size_t1_ml < true_ml <= size_t2_ml`, and `large` is `true_ml > size_t2_ml`. `size_strata.csv` has two kinds of row. An `arm` row per (arm, region, level, bin) gives `n`, `mean_dice` and `median_dice`, and leaves `mean_diff`, `median_diff`, `ci_low` and `ci_high` empty. A `diff` row per (comparison, region, level, bin), for `E3-E1`, `E4-E1`, `E4-E3` and `E3b-E3` (always first arm minus second arm, per subject), gives `n` (subjects in the bin), `mean_diff`, `median_diff`, `ci_low` and `ci_high`, and leaves `mean_dice` and `median_dice` empty. The CI is a 95% percentile bootstrap of the mean per subject diff: one index matrix `common.stats.bootstrap_indices(n_bin, resamples, seed)` per (region, level, bin), reused for all 4 comparisons in that bin, then `bootstrap_ci(d, indices, 0.95)`. `resamples` and `seed` are read from `experiments/0004-missing-eval/config.toml` (`bootstrap_resamples`, `seed`), as in spec 0004. A bin with `n` below 2 leaves the CI cells empty; a bin with `n` 0 still gets its rows, with `n` 0 and every value cell empty.
- **AC-8 Failure rates.** `failure_rates.csv`, per (arm, region, pattern 1 to 15): `n`, `n_fail` (seed averaged Dice strictly below 0.5), `n_fail_any_seed` (at least one of the 3 seeds strictly below 0.5) and `rate` (`n_fail / n`, empty when `n` is 0). A Dice of exactly 0.5 is not a failure.
- **AC-9 Empty truth.** `empty_truth.csv`, per (arm, region, pattern) where `n_empty > 0`: `n_empty` (subjects), `n_all_seeds_empty` (all 3 seeds have `pred_empty` true), `n_any_false_positive` (at least one seed has `pred_empty` false) and `mean_dice`. Counts come from the raw `pred_empty` flags, never from testing a float for equality with 1. `mean_dice` is a mean of a 0 or 1 quantity, and the table note says so. No HD95 is reported for empty cases.
- **AC-10 Disagreement.** `disagreement.csv`, per (arm, region, pattern): `n`, `n_flag` (seed averaged Dice `>= 0.5` and seed averaged HD95 strictly above `hd95_p90_mm` of that region) and `rate`.
- **AC-11 Worst subjects.** `worst.csv`, per (arm, region), the 10 subjects with the lowest seed averaged Dice at `complete` (pattern 1), among subjects with `gt_empty` false, with ties broken by `subject` as a text sort: `rank`, `subject`, `dice`, `hd95_mm`, `true_ml` and `size_bin`. Fewer than 10 such subjects gives fewer rows. This file stays under `results/` only. The thesis gets `worst_summary.csv` instead: per (arm, region, bin), the count of those 10 in that bin.
- **AC-12 Claim map.** `claim_map.csv` has one row per line of `compare-<fold>/verdict.txt`, plus one per line of `results/0007-confirmation/rq1-<fold>.txt` when that file exists (test only today, so val has 18 rows and test 24). Each line is parsed with `^(H\d[abc]?) (WT|TC|ET): (.+?) \((.*)\)$`. The row gives: `line` (group 1 and the region, for example `H3a TC`); `rq` (H1 is RQ1, H2 to H4 are RQ2); `comparison` (for H2 to H4, the first comma separated token inside the brackets, for example `E3b-E3`; for H1a the fixed text `E1, patterns 2 to 15 vs 1`; for H1b `E1, the 4 single missing patterns`); `test` (the fixed text per family in the Claim map rules below, where the H1 text includes the seed rule); `n` (`n_cases` of the compare, on every row); and `verdict` (group 3 verbatim, for example `agree, supported` or `equivalent`). Nothing is recomputed. A line that does not match the pattern exits 1.
- **AC-13 Descriptive and exploratory only.** No output has a p value or a test statistic column. Every `run.json` has `"exploratory": true`. Every table caption starts with `Exploratory, post hoc:`, except the claim map, which restates the locked verdicts. The pgfplots figure files carry no caption; the chapter's `figure` environment gives one, and it must start the same way. The check reads the CSV headers of every output, and none may contain `p_`, `stat` or `wilcoxon`.
- **AC-14 Seal holds.** No file in `SEALED_FILES` (`common/evaluation.py`) changes. `protocol_hash()` stays `48925eb52e0cbc05ee97ec1715484ad3cff7fc9573d8f3a68d6bf64abfe6745c`. All new code lives in `experiments/0008-error-analysis/` and only imports from `common/`.
- **AC-15 Outputs and rerun.** The outputs go to `results/0008-error-analysis/<fold>/`. `run.json` is written with status `running` before any computation, then `ok` at the end, or `failed` in a `finally` path on any error (the folder is created first). A folder whose `run.json` has status `ok` is refused unless `--rerun-reason "<text>"` is given, which is then stored in `run.json` (the same rule as E2). With `--out <folder>`, the outputs go to that folder instead, the refusal is skipped, and `cutpoints.json` is only read, never written.
- **AC-16 Tables and figure data.** `make_table.py --fold <fold>` writes the tables below to `writing/tables/0008-error-analysis-<fold>-<name>.tex`. Each is a full `table` environment with its own caption and label, like the existing `make_table.py` files. It also writes the figure data `writing/figures/0008-error-analysis-<fold>-<name>.csv` (aggregates only), and the pgfplots files `writing/figures/0008-error-analysis-<fold>-<name>.tex`. These are a bare `tikzpicture` with no caption, which the chapter wraps in a `figure` with its own caption. Nothing under `writing/` holds a subject ID. Layout (source, filter, columns):
  - `size`: `size_strata.csv`, `diff` rows; rows region × level × bin; columns the 4 comparisons as `mean_diff [ci_low, ci_high]`, with `n` per bin.
  - `failure`: `failure_rates.csv`; rows pattern 1 to 15 with `pattern_name`; columns arm × region, as `n_fail` (`n_fail_any_seed`).
  - `empty`: `empty_truth.csv`; rows region × pattern; columns per arm `n_all_seeds_empty / n_empty` and `n_any_false_positive`.
  - `disagree`: `disagreement.csv`; rows pattern 1 to 15; columns arm × region, as `n_flag`.
  - `worst-summary`: `worst_summary.csv`; rows arm × region; columns `small`, `medium`, `large` counts.
  - `claims`: `claim_map.csv`, all rows, all columns except `n`, with `n` in the caption.
  - Figure `size`: `size_strata.csv`, `arm` rows at `complete`; one panel per region; x is the bin, y is `mean_dice`, one series per arm.
  - Figure `failure`: `failure_rates.csv`; one panel per region; x is `pattern_id`, y is `rate`, one series per arm.
- **AC-17 Determinism.** Two runs on the same inputs give byte equal CSV and `.tex` outputs. `run.json` is outside this rule. Row order is fixed: arms or comparisons in the order E1, E3, E4, E3b (and E3-E1, E4-E1, E4-E3, E3b-E3); regions WT, TC, ET; levels `complete`, `incomplete`; bins `small`, `medium`, `large`; then `pattern_id`, then `rank`. Floats are written with `%.6f`, counts as plain integers, and empty cells as nothing between the commas.
- **AC-18 Check.** `check_error_analysis.py --fold <fold>` prints `PASS` or names each problem and exits 1. It checks: the row counts (AC-6, with `failure_rates` at 4 × 3 × 15 = 180 rows); `cutpoints_sha256` against the file; the input hashes against `compare-<fold>/run.json`; that a fresh run with `--out <scratch folder>` gives byte equal CSV and `.tex` files (AC-17); that no output CSV header contains `p_`, `stat` or `wilcoxon` (AC-13); and that no subject ID appears under `writing/`.
- **AC-19 Toy truth.** `tests/test_error_analysis.py` proves, on synthetic evals with a known answer: terciles and P90 on known values; a value equal to `size_t1_ml` lands in `small`; Dice 0.5 is not a failure; the AC-6 counts add up with empty cases present; the worst ties break by subject; seed averaging on values exact in binary; subject `00012` stays text and sorts before `00100`; `n_fail_any_seed` catches a subject failing in one seed only; a `cutpoints.json` with a different `git_commit` but equal numbers passes AC-5; one claim map line per verdict word; and each refusal in AC-1, AC-2, AC-4 (including equal size cut points), AC-5 and AC-15. Tests that need the real `results/` skip when it is absent (as on CI).

## Decision

**Chosen option**: Option 2: a separate descriptive error analysis on the locked outputs, val first, then test.

A new `experiments/0008-error-analysis/` reads the 24 sealed evals through the confirmation compare manifests. It derives descriptive, exploratory breakdowns with cut points frozen on val, and writes tables and pgfplots figure data. It changes no verdict and no sealed file.

**Implementation skills**: `scipy-best-practices` (`mindrally/skills`, `.claude/skills/scipy-best-practices/`) · `python-testing-patterns` (`wshobson/agents`, `.claude/skills/python-testing-patterns/`)

## Rationale

Reasoning and options: see [rationale.md](rationale.md).

## Feature design

**Data model sketch** (one CSV each under `results/0008-error-analysis/<fold>/`, plus one committed JSON):

| File | One row per | Columns | RQ |
|---|---|---|---|
| `experiments/0008-error-analysis/cutpoints.json` (committed, val only) | region (keyed object) | `size_t1_ml`, `size_t2_ml`, `hd95_p90_mm`; top level `compare_hash`, `eval_sha256` (12), `git_commit` | freeze |
| `size_strata.csv` | arm or comparison × region × level × bin | `kind` (`arm`/`diff`), `name` (`E1`… or `E3-E1`…), `region`, `level`, `bin`, `n`, `mean_dice`, `median_dice`, `mean_diff`, `median_diff`, `ci_low`, `ci_high` (empty on `arm` rows) | RQ2 (H3, H4) |
| `failure_rates.csv` | arm × region × pattern | `arm`, `region`, `pattern_id`, `pattern_name`, `n`, `n_fail`, `n_fail_any_seed`, `rate` | RQ1, RQ2 |
| `empty_truth.csv` | arm × region × pattern with `n_empty > 0` | `arm`, `region`, `pattern_id`, `pattern_name`, `n_empty`, `n_all_seeds_empty`, `n_any_false_positive`, `mean_dice` | RQ1, RQ2 |
| `disagreement.csv` | arm × region × pattern | `arm`, `region`, `pattern_id`, `pattern_name`, `n`, `n_flag`, `rate` | RQ1, RQ2 |
| `worst.csv` (results only) | arm × region × rank 1..10 | `arm`, `region`, `rank`, `subject`, `dice`, `hd95_mm`, `true_ml`, `size_bin` | RQ2 |
| `worst_summary.csv` | arm × region × bin | `arm`, `region`, `bin`, `count` | RQ2 |
| `claim_map.csv` | verdict line | `line`, `rq`, `comparison`, `test`, `n`, `verdict` | RQ1, RQ2 |
| `run.json` | the run | `fold`, `status`, `exploratory`, `compare_id`, `compare_hash`, `run_ids`, `eval_sha256`, `cutpoints_sha256`, `git_commit`, `git_dirty`, `rerun_reason`, `protocol_hash` | provenance |

Arms are `E1`, `E3`, `E4`, `E3b` (keys `e1`…`e3b` in the compare `run.json`). Regions are WT, TC, ET. Bins are `small`, `medium`, `large`.

**State transitions**: an output folder goes `running` → `ok` or `failed` (AC-15). `cutpoints.json` goes absent → written by the val run → committed by the human → read only by the test run.

**API surface** (command line):

| Command | Key inputs | Key outputs | Who runs | Key errors (exit 1) |
|---|---|---|---|---|
| `error_analysis.py --fold val` | `compare-val/run.json`, 12 val evals | `cutpoints.json`, `results/0008-error-analysis/val/*` | AI or human (CPU, seconds) | hash mismatch, row count, `true_ml` mismatch, cut points differ, finished folder |
| `error_analysis.py --fold test` | `compare-test/run.json`, 12 test evals, committed `cutpoints.json` | `results/0008-error-analysis/test/*` | human, once, after the val commit | cut points absent, untracked, dirty or not matching val |
| `make_table.py --fold <fold>` | `results/0008-error-analysis/<fold>/` | `writing/tables/0008-*`, `writing/figures/0008-*` | AI or human | folder not `ok` |
| `check_error_analysis.py --fold <fold>` | the finished folder | `PASS` or problems | AI or human | any AC-18 problem |
| `--rerun-reason "<text>"` | on `error_analysis.py` | stored in `run.json` | human | missing on a finished folder |
| `--out <folder>` | on `error_analysis.py`, used by the check | outputs to that folder, `cutpoints.json` read only | check script | none beyond AC-1, AC-2, AC-5 |

**Value sourcing**:

| Action | Value | Source |
|---|---|---|
| inputs | run ids, eval hashes, `n_cases`, `compare_hash` | `results/0007-confirmation/compare-<fold>/run.json` |
| inputs | per case `dice`, `hd95_mm`, `true_ml`, `gt_empty` | the 12 `metrics.csv` (spec 0004, empty rule from `common/metrics.py`) |
| seed averaging | mean over 3 seeds | spec 0006 AC-11 |
| cut points | terciles, P90 | val, AC-4, frozen in `cutpoints.json` |
| failure | Dice < 0.5 | this spec, a round project choice fixed before any analysis run (disclosure in `rationale.md`) |
| bootstrap | 10,000 resamples, seed 42, 95%, percentile linear | `experiments/0004-missing-eval/config.toml` (`bootstrap_resamples`, `seed`), read, never copied |
| claim map test text | per family | the Claim map rules below, taken from specs 0004, 0005 and 0006 |
| claim map verdict | verdict word | `verdict.txt`, `rq1-<fold>.txt` verbatim |
| pattern names | `pattern_name` | `metrics.csv` |
| `protocol_hash` | hash | `common.evaluation.protocol_hash()` |

**Claim map rules** (the `test` column, fixed text):
- H1a: Wilcoxon signed rank per pattern 2 to 15 against pattern 1, Holm over 14, Dice; all 14 must fall (spec 0004).
- H1b: Friedman over the 4 single missing patterns, Holm over 3 groups, Dice (spec 0004).
- H1 seed rule: all 3 E1 seeds must agree (spec 0006 AC-30).
- H2a to H2c: Wilcoxon signed rank on the seed averaged incomplete mean, Holm over 9, all 3 seeds must agree (specs 0005 and 0006 AC-13, AC-32).
- H3a, H3b: 95% bootstrap CI of the mean Dice diff at pattern 1 against a margin of 0.015 (spec 0006 AC-14).
- H4: gain at complete input and a 90% CI bound above minus 0.015 at incomplete, intersection union, no Holm (spec 0006 AC-15).

**Key invariants**:
- The experiment folder is `0008-error-analysis`, not `0007`: folder numbers are build order and `0007-confirmation` already exists (see `experiments/AGENTS.md`). The spec number and folder number differ on purpose.
- No verdict, threshold, pattern, region, metric or margin of spec 0006 changes (its AC-22).
- Cut points are computed only from val and frozen before any test run.
- Every case is counted exactly once (AC-6).
- The subject is the unit, and seed averaged values are the only values used.

**Security model**: No MRI volumes, masks or derived images are made. Subject IDs appear only in `results/` (gitignored). `writing/` and `cutpoints.json` hold aggregates only (AGENTS.md, medical data rule). The data terms in `data/DATA.md` are unchanged.

**Configuration required**: none. No new dependency: pgfplots is part of the installed TeX Live, and the Python side uses pandas, NumPy and SciPy already in `uv.lock`.

**Critical test scenarios**:
- Happy path: a toy compare with 12 synthetic evals runs on val, writes `cutpoints.json` and all outputs, then runs on test, and the check prints `PASS`. Verifies AC-1 to AC-12, AC-15, AC-18.
- Failure case: a test run with `cutpoints.json` uncommitted, edited, or not matching val exits 1 and writes nothing. Verifies AC-5.
- Regression: the val run is committed in a later commit than the one it ran on, and the test guard still passes, because `git_commit` is not compared. Verifies AC-4, AC-5.
- Failure case: one eval's `true_ml` differs from another's by 0.01 and the run exits 1. Verifies AC-2.
- Boundary: Dice exactly 0.5 and `true_ml` exactly at a cut point land as AC-8 and AC-7 say. Verifies AC-7, AC-8.
- Privacy: a grep for the toy subject IDs under the written `writing/` files finds none. Verifies AC-16.

## Build plan

Tracer Bullet: one analysis on val, end to end from the sealed evals to a table, then widen.

1. Thin thread: `experiments/0008-error-analysis/error_analysis.py --fold val` with input loading and hash checks, seed averaging, `cutpoints.json`, `size_strata.csv` only, and `run.json` with the rerun rule. A `make_table.py` that writes the size table. Toy tests for these. Satisfies **AC-1**, **AC-2**, **AC-3**, **AC-4**, **AC-7**, **AC-13**, **AC-14**, **AC-15**, **AC-17**.
2. Widen: `failure_rates`, `empty_truth`, `disagreement`, `worst`, `worst_summary`, and the AC-6 count invariant, with toy tests. Satisfies **AC-6**, **AC-8**, **AC-9**, **AC-10**, **AC-11**.
3. Claim map parser on `verdict.txt` and `rq1-<fold>.txt`, with a toy of every verdict word. Satisfies **AC-12**.
4. All tables, figure CSVs and pgfplots files. Compile them once through a scratch LaTeX stub. Satisfies **AC-16**.
5. The test fold guard and `check_error_analysis.py`, the remaining toy truth tests, the seal test, the `0008-error-analysis` row in `experiments/AGENTS.md`, and the import test folder set. Satisfies **AC-5**, **AC-14**, **AC-18**, **AC-19**.
6. Real runs (fast, CPU only): val run, then look at the outputs, then commit `cutpoints.json` and copy its values into *Frozen cut points* below in the same commit. Then the test run once, `check_error_analysis.py` on both, and `make_table.py` on both. Satisfies **AC-4**, **AC-5**, **AC-18** on real data.

## Frozen cut points

Filled from `cutpoints.json` in the commit of build step 6 (2026-12-03), before the test run. Values copied at full precision (Python `repr`), no rounding. Val `compare_hash` `609c8d2506644c03dc61423e68e10c0a11ad86cb61ff620324409b73b79785bd`, 12 val `eval_sha256` (in the file).

| Region | `size_t1_ml` | `size_t2_ml` | `hd95_p90_mm` |
|---|---|---|---|
| WT | 62.004 | 119.74366666666666 | 18.312342039744063 |
| TC | 18.955 | 45.236666666666665 | 12.616742579142253 |
| ET | 11.994 | 26.241 | 9.73411495685578 |

## Consequences

**Positive**:
- The thesis can explain the H3 cost in TC and ET with numbers, without touching a verdict.
- Each H line gets its method in one generated table, which closes the first half of the feature 11 done rule.
- No new dependency, and no ADR needed.

**Negative / tradeoffs**:
- All results are exploratory. The thesis cannot claim, for example, that "dropout costs more in small tumours"; it can only describe it.
- Tercile bins have about 76 test subjects each, so the per bin CIs will be wide, mostly on ET.
- The Dice 0.5 cutoff and the 10 worst are project choices with no cited source. The thesis must say so.
- pgfplots figures are slower to compile than images, and a style change means editing `.tex`.

**Neutral**:
- `results/0008-error-analysis/` is gitignored like all `results/`; only `cutpoints.json` is committed.
- Whether `writing/figures/` generated files are committed is left to feature 12 (the same open question as `writing/tables/`).

## Follow-up

- [ ] Feature 12: decide whether generated `writing/figures/` and `writing/tables/` files are committed.
- [ ] Results chapter: a bootstrap CI that excludes zero is not a finding (72 unadjusted intervals in `size_strata`); describe sizes, never claim from them. A seed averaged failure can hide a subject that fails in one seed; report `n_fail_any_seed` beside it.
- [ ] Results chapter: state the val terciles and the P90 rule as computed on val only, state the Dice 0.5 cutoff as a round project choice with the disclosure in `rationale.md` (E1 seed 42 test counts were seen while this spec was designed), and mark every error analysis number as exploratory.
- [ ] `/sync` after the build: add `0008-error-analysis` to the E number table in `experiments/AGENTS.md` (it is an analysis of E1, E3, E4 and E3b, not a new E number).
