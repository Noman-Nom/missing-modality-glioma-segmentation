# experiments/

## Overview
Code for all experiments: data audit, splits, training, missing-modality evaluation. Shared code is in `common/`; each experiment is an `NNNN-name/` folder.

## Stack
Python 3, PyTorch, MONAI, NiBabel, NumPy, SciPy, pandas. 4 GB GPU: patch training, batch size 1, mixed precision. Versions are pinned in `uv.lock` at the repo root (ADR 0001).

## Key files
- `common/data.py` loaders, per-dataset label and channel mapping; the one `BRATS_ID_RE` and `ALLOWED_LABELS` (import them, never redefine)
- `common/missing.py` missing-modality patterns and how a missing channel is represented
- `common/metrics.py` Dice, sensitivity, precision, HD95 (empty-region rules defined once)
- `common/seed.py` one function that sets all seeds
- `common/model.py` the compact 3D U-Net and sliding window prediction
- `common/runlog.py` config loading, config hash, git and version info, `run.json`
- `common/training.py` the shared training loop, val, checkpoints, resume and failure handling; E3 and E4 reuse it through `batch_hook`, `image_hook` and `val_patterns`. At a val point the `train_log.csv` row is flushed before `last.pt`, so every `last.pt` stays resumable
- `common/strategies.py` the missing modality strategies, chosen by `[strategy]` in a config: the pattern draw, the E3 and E4 hooks, the check of the name. It reads no case
- `NNNN-name/config.toml` one config per experiment

## Commands
Run from the repo root. Each script's docstring holds its exact run line.
- Tracer (0002): `uv run python experiments/0002-tracer-bullet/train.py [--quick]`, then `evaluate.py --run <dir>`, `make_table.py --run <dir>`, `check_tracer.py <dir>`.
- Error analysis (0008): `error_analysis.py --fold val`, commit `cutpoints.json`, then `--fold test` once (refused unless the file is committed, clean and equal to val), then `check_error_analysis.py --fold <fold>` and `make_table.py --fold <fold>`. A finished folder needs `--rerun-reason`.
- Complete input cost (0010): `train.py --config <e8|e9|e3x>.toml --seed N`, `check_complete_cost.py`, `select.py` (rule frozen, refuses while uncommitted), `compare_v2.py --fold val|test [--preflight]`, `open_test.py --fold test --open-test` (the `prereg-v2` gate) or `--fold val --proof --out <scratch>`, `make_table.py`. Human steps in `0010-complete-cost/KAGGLE.md`. No file in `SEALED_FILES` (prereg-v1) or `SEALED_V2` changes after its tag.
- Thesis build (0009): `build_assets.py [--only <id>]` rebuilds `writing/tables/` and `writing/figures/` from `assets.toml`, then `check_thesis.py [--final]`. A new table, figure or number is a new `assets.toml` entry, never a hand edit. `pack_results.py` and `unpack_results.py` move `results/` (no weights) as one private archive; the clean clone steps are in `0009-thesis-build/REPRODUCE.md`.
- Checks: `check_audit.py`, `check_splits.py`, `check_tracer.py` in each experiment folder.
- Split reproduce check: `make_splits.py --out <tmp>/splits.csv`, then `check_splits.py --compare <tmp>/splits.csv`. Never regenerate over `data/splits/splits.csv`.
- Tests import `common` because `pyproject.toml` puts `experiments/` on the pytest path.

## Conventions
- One config file per experiment; seeds set in one function.
- Outputs go only to `results/<experiment>/`. Generated LaTeX tables go to `writing/tables/`, generated figure data and pgfplots files to `writing/figures/`.
- Each run prints the config hash and the git commit.
- Notebooks may explore, but results come from scripts.
- Scripts run nothing on import: work goes in `main()` under `if __name__ == "__main__":` (tested in `tests/test_experiment_scripts.py`).
- Missing-modality patterns are defined before running and evaluated on the same subjects for every method.

## Import direction
Experiments import from `common/`, never from each other. E3 and E4 run the E1 and E2 scripts as commands (`train.py`, both `evaluate.py`), never by import.

## Naming
`NNNN-short-name`, snake_case modules, region names exactly WT, TC, ET, modality names T1, T1ce, T2, FLAIR.

Folder numbers are build order. E numbers (E0 to E7, defined in `context/project-overview.md`) are thesis labels. This table is the one mapping (spec 0002):

| E number | Thesis label | Folder |
|---|---|---|
| E0 | Data inspection | `0000-data-audit` |
| E1 | Complete input baseline | `0003-baseline` |
| E2 | Missing modality evaluation | `0004-missing-eval` |
| E3 | Modality dropout | `0005-strategies` |
| E4 | Modality dropout plus presence indicator | `0005-strategies` |
| E3b | Exposure: half of training on complete input, on the E3 base | `0007-confirmation` |
| E8 | Distillation from E1 on the E3 base (complete input cost remedy; spec 0009) | `0010-complete-cost` |
| E9 | Complete input fine tune of E3, 8000 iterations (spec 0009) | `0010-complete-cost` |
| E3x | E3 trained 8000 iterations longer with dropout, the control for E9 (spec 0009) | `0010-complete-cost` |
| none | Error analysis of E1, E3, E4 and E3b (descriptive, exploratory; spec 0007) | `0008-error-analysis` |
| none | Thesis build: rebuilds every thesis table, figure and number from `results/` (trains and evaluates nothing; spec 0008) | `0009-thesis-build` |
| E5 to E7 | Extensions | folder added here when built |
| none | Infrastructure: subject level split | `0001-splits` |
| none | Infrastructure: tracer bullet | `0002-tracer-bullet` |

## Gotchas
- Label values and channel order must come from the audit, not memory. MSD and BraTS differ.
- GPU nondeterminism: record settings used for determinism checks.

## Agent skills / related specs
See `docs/specs/thesis/` and `.claude/skills/`.
