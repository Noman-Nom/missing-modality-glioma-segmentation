# Verify: remove the complete input cost · spec 0009 · 2026-12-05
_Steps derived from spec 0009 acceptance criteria. `/check verify` runs these; `/test` locks the durable ones. The human runs add to it._

## Commands
- [ ] `uv run pytest -q` → all pass, including the new tests of `0010-complete-cost` → AC-2, AC-3, AC-5, AC-8, AC-11, AC-15, AC-16, AC-23
- [ ] `uv run ruff check .` → clean → AC-27
- [ ] `git diff --quiet prereg-v1 HEAD -- <SEALED_FILES>` → exit 0 → AC-11
- [ ] `uv run python experiments/0010-complete-cost/train.py --config experiments/0010-complete-cost/e8.toml --quick --out <tmp>` (then `e9.toml`, `e3x.toml`) → status ok, `source.json` written, 4 input channels → AC-1, AC-4, AC-28
- [ ] `uv run python experiments/0010-complete-cost/check_complete_cost.py --runs experiments/0010-complete-cost/runs.toml` on an empty manifest → names every empty pilot slot → AC-5, AC-13
- [ ] `uv run python experiments/0010-complete-cost/open_test.py --run <any run> --fold test --open-test` today → exit 2, `test gate, nothing read`, no tag named → AC-23

## Value sourcing
- [ ] Teacher and start weights: point a seed at the wrong E1 or E3 folder in a copy of `0007-confirmation/runs.toml` → `train.py` exit 2 → AC-4
- [ ] `alpha`: set 0 in a copy of `e8.toml` → the soft label equals the hard label → AC-2
- [ ] Floor and tie widths: a toy pilot 0.0015 apart picks the cheaper arm, 0.0025 apart picks the higher → AC-8
- [ ] Comparator evals: a toy manifest whose `[e3]` differs from `0007-confirmation/runs.toml` → exit 2 → AC-14
- [ ] Expected GPU: a val eval `run.json` with another `gpu` → the gate refuses → AC-23

## Acceptance criteria coverage
- Code ACs: AC-1 to AC-5, AC-8, AC-11 to AC-20, AC-23 to AC-25, AC-27 to AC-29 by the steps above and the tests.
- Human run ACs, checked from records after the runs: AC-6, AC-7, AC-9, AC-10, AC-21, AC-22, AC-26.
