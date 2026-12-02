# 0007. Error analysis: verify

How `/check verify` proves each acceptance criterion in [index.md](index.md). Every step is CPU only and takes seconds, so the AI may run all of them. Commands run from the repo root with `UV_PROJECT_ENVIRONMENT` and `UV_LINK_MODE=copy` set (ADR 0001).

## Fast

- [ ] `uv run pytest -q tests/test_error_analysis.py` → all pass → AC-1 to AC-12, AC-15, AC-17, AC-19
- [ ] `uv run pytest -q tests/test_common_strategies.py` → the pin test passes, `protocol_hash()` unchanged → AC-14
- [ ] `git diff 62caa5e -- $(python -c "from common.evaluation import SEALED_FILES; print(*SEALED_FILES)")` (run with `PYTHONPATH=experiments`) → empty → AC-14
- [ ] `uv run ruff check .` → clean
- [ ] A toy run, then read the header line of every output CSV → none contains `p_`, `stat` or `wilcoxon` → AC-13

## Real data, val

- [ ] `uv run python experiments/0008-error-analysis/error_analysis.py --fold val` → `status ok`, `cutpoints.json` written → AC-1 to AC-4
- [ ] `uv run python experiments/0008-error-analysis/check_error_analysis.py --fold val` → `PASS` → AC-6, AC-17, AC-18
- [ ] Run again with no `--rerun-reason` → exit 1, folder unchanged → AC-15
- [ ] Before the commit: `error_analysis.py --fold test` → exit 1, cut points untracked → AC-5
- [ ] `worst.csv` subjects read like `BraTS-GLI-…` IDs or zero padded text, never a bare integer → AC-1
- [ ] Commit `cutpoints.json`, and copy its values into *Frozen cut points* in `index.md` in the same commit → AC-5
- [ ] Edit one value in a scratch copy of the repo, then `--fold test` → exit 1 (does not match val) → AC-5

## Real data, test

- [ ] `error_analysis.py --fold test` → `status ok`, `cutpoints_sha256` equals `sha256sum experiments/0008-error-analysis/cutpoints.json` → AC-5
- [ ] `check_error_analysis.py --fold test` → `PASS`; `failure_rates.csv` has 180 rows; for every (arm, region, pattern), `n` plus `n_empty` = 228 → AC-6, AC-18
- [ ] `make_table.py --fold val` and `--fold test` → 6 tables, 2 figure CSVs and 2 pgfplots files each; every table caption except the claims starts `Exploratory, post hoc:`; the pgfplots files hold no caption → AC-13, AC-16
- [ ] `grep -rln "BraTS-GLI-" writing/tables/0008-* writing/figures/0008-*` → no output → AC-16
- [ ] `claim_map.csv` on test has 24 rows (6 H1, 9 H2, 6 H3, 3 H4), and each `verdict` matches the verdict line by eye → AC-12
- [ ] The tables and figures compile once under XeLaTeX through a scratch stub → AC-16

## Not covered yet

Nothing is built. Every box is open until `/develop` builds the spec.
