# Verify: remove the complete input cost · spec 0009 · 2026-12-05
_Steps derived from spec 0009 acceptance criteria. `/check verify` runs these; `/test` locks the durable ones. The human runs add to it._

## Commands
- [x] `uv run pytest -q` → all pass, including the new tests of `0010-complete-cost` → AC-2, AC-3, AC-5, AC-8, AC-11, AC-15, AC-16, AC-23
- [x] `uv run ruff check .` → clean → AC-27
- [x] `git diff --quiet prereg-v1 HEAD -- <SEALED_FILES>` → exit 0 → AC-11
- [x] `uv run python experiments/0010-complete-cost/train.py --config experiments/0010-complete-cost/e8.toml --quick --out <tmp>` (then `e9.toml`, `e3x.toml`) → status ok, `source.json` written, 4 input channels → AC-1, AC-4, AC-28
- [x] `uv run python experiments/0010-complete-cost/check_complete_cost.py --runs experiments/0010-complete-cost/runs.toml` on an empty manifest → names every empty pilot slot → AC-5, AC-13
- [x] `uv run python experiments/0010-complete-cost/open_test.py --run <any run> --fold test --open-test` today → exit 2, `test gate, nothing read`, no tag named → AC-23

## Value sourcing
- [ ] Teacher and start weights: point a seed at the wrong E1 or E3 folder in a copy of `0007-confirmation/runs.toml` → `train.py` exit 2 → AC-4
- [ ] `alpha`: set 0 in a copy of `e8.toml` → the soft label equals the hard label → AC-2
- [ ] Floor and tie widths: a toy pilot 0.0015 apart picks the cheaper arm, 0.0025 apart picks the higher → AC-8
- [ ] Comparator evals: a toy manifest whose `[e3]` differs from `0007-confirmation/runs.toml` → exit 2 → AC-14
- [ ] Expected GPU: a val eval `run.json` with another `gpu` → the gate refuses → AC-23

## Acceptance criteria coverage
- Code ACs: AC-1 to AC-5, AC-8, AC-11 to AC-20, AC-23 to AC-25, AC-27 to AC-29 by the steps above and the tests.
- Human run ACs, checked from records after the runs: AC-6, AC-7, AC-9, AC-10, AC-21, AC-22, AC-26.

## Milestone 1, training thread (added 2026-12-06 by /develop)
- [x] `uv run pytest -q tests/test_complete_cost_train.py` → 30 passed → AC-1 to AC-4, AC-5 (eval scripts accept arm runs)
- [x] `uv run python experiments/0010-complete-cost/train.py --config experiments/0010-complete-cost/<e8|e9|e3x>.toml --quick --out <scratch>` for each arm → `status ok`, 10 iterations → AC-28 (quick part)
- [x] E8 quick run `source.json` → `arm` `e1`, `role` `teacher`, `run_id` `20261103-023817-f9b3afb6`, `best_sha256` equal to `sha256sum` of that run's `checkpoints/best.pt` → AC-4 (teacher weights row)
- [x] E9 and E3x quick runs → `source.json` names the E3 seed 42 run, role `init`; best val score near 0.7 at step 5, while E8 from scratch is near 0 → AC-3 (start weights row)
- [x] Any arm with `--seed 45` → exit 2, `no e1 run for seed 45` or `no e3 run for seed 45`, no run folder → AC-4
- [ ] A copy of `e8.toml` with `alpha = 0` → same `train_log.csv` losses as an E3 quick run at seed 42 → AC-2 (alpha row)
- [ ] `iterations`, `val_every`, `warmup`, `lr` in a full E9 or E3x run's `config.toml` → 8000, 1000, 200, 1e-4, and `val_log.csv` has 8 val points → AC-1 (iterations, lr, warmup row)
- [x] `git diff --quiet prereg-v1 HEAD -- <SEALED_FILES>` → exit 0 → AC-11

## Milestone 2, selection thread (added 2026-12-06 by /develop)
- [x] `uv run pytest -q tests/test_complete_cost_select.py` → 44 passed → AC-5, AC-6, AC-8, AC-13, AC-28
- [x] `uv run python experiments/0010-complete-cost/check_complete_cost.py --runs experiments/0010-complete-cost/runs.toml` on today's manifest → exit 1, one line per empty pilot slot (`e8 seed42: empty`, `e9 …`, `e3x …`) → AC-5, AC-13
- [x] `uv run python experiments/0010-complete-cost/select.py --runs experiments/0010-complete-cost/runs.toml` today → exit 2, the 3 empty pilot slots named, `nothing written`, no `results/0010-complete-cost/selection.json` → AC-8
- [ ] Edit `select.py` without committing, run it → exit 2 `uncommitted changes`, and no eval is opened (the test `test_an_uncommitted_rule_reads_no_eval` proves the second part) → AC-8 (rule in git first)
- [ ] Floor and tie widths: `FLOOR = 0.015`, `TIE = 0.002` in `select.py`; a toy arm `TIE / 2` below the best picks the cheaper arm, `2 * TIE` below picks the higher one; an arm at exactly E3 on `complete_tcet` is not eligible → AC-8 (floor and tie row)
- [ ] Comparator evals: E1 and E3 seed 42 come from `results/0007-confirmation/evals/` (found, pass `check_rules`, 114 subjects); a same named eval in `results/0010-complete-cost/evals/` wins over the 0007 one → AC-7, AC-8 (comparator row)
- [ ] `experiments/0010-complete-cost/runs.toml` `[e1]` and `[e3]` equal `experiments/0007-confirmation/runs.toml`; changing one path makes `check_complete_cost.py` print `[e1] differs` → AC-13
- [x] Kaggle step 1: `memory_test.py` on the T4 → `MEASURED`, peak VRAM, s/iter, val s/case and projected hours copied into the KAGGLE.md table before the pilot → AC-28
- [x] Kaggle cell 2 of every pilot notebook → 6 lines `ok`: each E1 and E3 `best.pt` copied from `brats-confirmation-test` matches the sha256 pinned from the laptop copy, so `source.json` will pass `check_complete_cost.py` → AC-4, AC-5 (teacher and start weights row)
- [x] After the pilot: `check_complete_cost.py` → `PASS: 3 run(s) checked`; `select.py` twice → byte identical `selection.json` (`sha256sum`), committed as `experiments/0010-complete-cost/selection.json` → AC-5, AC-7, AC-8

## Build step 4, comparison (added 2026-12-06 by /develop)
- [ ] `uv run pytest -q tests/test_complete_cost_compare.py` → 42 passed → AC-9, AC-14 to AC-20, AC-29
- [x] `uv run python experiments/0010-complete-cost/compare_v2.py --runs experiments/0010-complete-cost/runs.toml --fold val` today → exit 2, `selection.json missing`, nothing written → AC-14
- [ ] Chosen arm: a toy `selection.json` with `chosen = "e8"` → no H8 line, 15 summary rows; `"e9"` → 12 verdict lines, 18 rows, E3x needs 3 seeds; `"none"` → exit 2 `says none` → AC-9, AC-16 (X source row)
- [ ] Comparator evals: an E1 or E3 eval put only in `results/0010-complete-cost/evals/` is not found (exit 2, eval missing); they come from `results/0007-confirmation/evals/` → AC-14 (comparator row)
- [ ] Margin: `EQUIV_MARGIN = 0.015` in `compare_v2.py`; one seed at `0.02` under an equivalent averaged H5 reads `split` → AC-16 (margin row)
- [ ] Protocol hash: `EXPECTED_PROTOCOL_HASH` equals the one in `compare_seeds.py` and `protocol_hash()` today → AC-29 (expected hash row)
- [ ] Statistics: `alpha`, `bootstrap_resamples` and the bootstrap `seed` come from the eval `config.toml`, and `config_hash` must be equal across all evals → AC-15 (statistics row)
- [ ] E3 minus E1 through `compare_v2.py` gives the same words and numbers as the `compare_seeds.py` H3a lines, and the same `seeds_above` counts → AC-15, AC-29
- [ ] `make_table.py` on a toy compare → 4 tables, each caption starts with `Development fold, not a test result.` (or the prereg-v2 test sentence); `status` not `ok` → exit 1, no table written → AC-20
- [x] `git diff --quiet prereg-v1 HEAD -- <SEALED_FILES>` → exit 0 → AC-11

## Amendment 2026-12-06 (AC-9, AC-12, AC-14, AC-21, AC-22)
- [ ] `compare_v2.py --fold val` with no committed `experiments/0010-complete-cost/selection.json`, then with `chosen: "none"`, then with `chosen: "e7"` → exit 2 each time, nothing written → AC-14
- [ ] A toy manifest with `[e8] seed43` filled while `chosen` is `e9` → exit 2, `did not go on` → AC-9, AC-14
- [ ] Toy evals at 3 seeds → `per_seed.csv` has rows with seed `43+44` for every AC-16 contrast, each equal to the mean over seeds 43 and 44 only; the seeds table of `make_table.py` shows them → AC-9, AC-20
- [ ] After build step 5: `SEALED_V2` is exactly the 11 file tuple of AC-12, in order, and a one byte change to any of the five new entries (`check_complete_cost.py`, `0003-baseline/check_baseline.py`, `0005-strategies/e3.toml`, `0003-baseline/config.toml`, `selection.json`) moves `compare_hash_v2()`; an edited `selection.json` after a toy `prereg-v2` tag is refused by the gate → AC-12
- [ ] Before the tag: `results/0010-complete-cost/compare-val/run.json` does not exist yet, so no stored `compare_hash_v2` predates the new seal → AC-12, AC-21

## Build step 5 (2026-12-06: AC-11, AC-12, AC-23, AC-24, AC-25)
- [x] `uv run pytest -q tests/test_complete_cost_open_test.py tests/test_complete_cost_compare.py` → all pass → AC-11, AC-12, AC-23 to AC-25
- [x] `uv run python experiments/0010-complete-cost/open_test.py --run <the E3 seed 42 run> --fold test --open-test` on this checkout → exit 2 under `test gate, nothing read`, naming the missing tag, the comparator run and the missing val record; `results/0010-complete-cost/` is not created → AC-23
- [x] `open_test.py ... --fold test --open-test --rerun-reason x` → exit 2, `not allowed on test` → AC-23, AC-26
- [x] `open_test.py --run <any> --fold val --proof --out results/scratch` → exit 2, `a proof goes to a scratch folder` → AC-25
- [x] `compare_v2.py --runs experiments/0010-complete-cost/runs.toml --fold test --preflight` before `selection.json` → exit 2, `selection.json missing`, no `preflight-v2.json` → AC-24
- [x] `compare_v2.py ... --fold val --preflight` → exit 2, `only for --fold test` → AC-24
- [x] Human, Kaggle T4, after `selection.json` (KAGGLE.md step 5): the proof of E3 seed 42 ends in `proof PASS`; record date, commit and the line in `context/progress-tracker.md` → AC-25
- [x] Human, before the tag: `git diff --quiet prereg-v1 HEAD -- <SEALED_FILES>` exits 0 → AC-11

## Value sourcing (build step 5)
- [ ] Expected GPU: a toy val eval with `gpu` Tesla T4 against a session without it → `run it in a T4 session` → AC-23
- [ ] Preflighted commit: a toy `preflight-v2.json` naming another commit → `preflight passed on <other>` → AC-23
- [ ] Sealed sets: a one byte change to any of the 5 added `SEALED_V2` files moves `compare_hash_v2()` → AC-12
- [ ] Tag name: no `prereg-v2` tag → `is the tag missing?`, never `a v2 sealed file differs` → AC-23
