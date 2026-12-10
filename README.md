# Segmenting Gliomas When Sequences Are Missing

**A controlled comparison of training strategies for incomplete multimodal MRI**

Master's thesis, Data Science (09.04.01), NUST MISIS. Student: Qarar Hussain. Supervisor: Kalitin Denis Vladimirovich.

Brain tumour MRI is normally read from four sequences (T1, T1ce, T2, FLAIR), but in practice one or more are often missing. This project trains a 3D U-Net on BraTS 2023 adult glioma (GLI) data and measures, on a held-out test set of 228 patients, how segmentation degrades for all 15 missing-sequence patterns and which training strategy protects the model. It is a controlled, reproducible, subject-level empirical study on a small GPU budget, with hypotheses preregistered in public git tags. **It is research code, not a clinical tool.**

> **Status (10 December 2026).** The main study is finished and tested: 12 models (4 strategies × 3 seeds), one test opening under the `prereg-v1` tag. A follow-up study on removing the complete-input cost is running: its validation pilot chose distillation (E8), `prereg-v2` was tagged on 9 December 2026, and E8 seed 43 is training on Kaggle. Thesis prose is the main remaining work. Live tracker: [`context/progress-tracker.md`](context/progress-tracker.md).

---

## Contents

- [Research questions](#research-questions)
- [Key results](#key-results)
- [Experiments](#experiments)
- [How the study guards against bias](#how-the-study-guards-against-bias)
- [Data](#data)
- [Setup](#setup)
- [Reproducing the pipeline](#reproducing-the-pipeline)
- [Tests and checks](#tests-and-checks)
- [Writing](#writing)
- [Repository map](#repository-map)
- [Documentation and decisions](#documentation-and-decisions)
- [Working with AI agents](#working-with-ai-agents)
- [Roadmap](#roadmap)
- [Limitations](#limitations)

## Research questions

| | Question | Status |
|---|---|---|
| **RQ1** | How much does segmentation (Dice, HD95 for whole tumour WT, tumour core TC, enhancing tumour ET) change when one or more modalities are missing? | Answered on test |
| **RQ2** | Which practical strategy works best under identical conditions: zero filling, modality dropout, presence indicators? Sub-question: what does robustness cost on complete input, and can it be removed? | Main part answered on test; the cost follow-up is running |
| **RQ3** | (optional) Do self-supervised pretraining or reduced labels help? | Not started |
| **RQ4** | (optional) Do results transfer to an independent dataset? | Not started; MSD Task01 is not shown independent of BraTS |

## Key results

Test set, 228 patients, mean Dice over seeds 42, 43 and 44. Source: `results/0007-confirmation/compare-test/` (produced by `experiments/0007-confirmation/compare_seeds.py`). "Incomplete" is the mean over the 14 incomplete patterns.

| Arm | Complete WT | Complete TC | Complete ET | Incomplete WT | Incomplete TC | Incomplete ET |
|---|---|---|---|---|---|---|
| E1 baseline (zero fill) | 0.906 | 0.888 | 0.848 | 0.583 | 0.457 | 0.347 |
| E3 modality dropout | 0.900 | 0.863 | 0.827 | 0.842 | 0.736 | 0.632 |
| E4 dropout + presence indicator | 0.898 | 0.862 | 0.823 | 0.836 | 0.731 | 0.626 |
| E3b exposure control | 0.901 | 0.876 | 0.837 | 0.828 | 0.714 | 0.612 |

Preregistered verdicts, as written by the scripts:

| Hypothesis | Question | Verdict (WT / TC / ET) |
|---|---|---|
| H1a, H1b | Every incomplete pattern is worse than complete input; the drop depends on which sequence is missing | supported / supported / supported (all 3 seeds) |
| H2a | E3 beats E1 on incomplete input | supported in all three (+0.259 / +0.279 / +0.286) |
| H2b | E4 beats E1 on incomplete input | supported in all three |
| H2c | E4 beats E3 | not supported in all three |
| H3a, H3b | Cost of E3 / E4 on complete input (margin 0.015) | equivalent / cost / cost |
| H4 | More complete exposure (E3b) removes the cost and keeps robustness | not supported in all three |

In plain words:
- **T1ce is essential for TC and ET**: without it, the baseline's ET Dice falls from 0.85 to 0.03–0.10. **FLAIR is essential for WT**: without it, WT falls from 0.91 to 0.61. A single sequence gives the baseline a Dice near zero.
- **Modality dropout works**: about +0.26 to +0.29 Dice on incomplete input.
- **Presence indicators add nothing** over plain dropout.
- **Robustness costs about 0.02 Dice on TC and ET** when all four sequences are present.

Follow-up pilot (validation only, seed 42, used for selection, not a test result; source `results/0010-complete-cost/selection.json`): E8 distillation 0.8584 complete TC/ET and 0.7449 incomplete, against E3 at 0.8519 / 0.7408. E8 was chosen by a rule committed before any pilot number existed.

## Experiments

Folder numbers are build order; E numbers are the thesis labels. The full mapping is in [`experiments/AGENTS.md`](experiments/AGENTS.md).

| E | What | Folder | Status |
|---|---|---|---|
| E0 | Data audit of all 1,470 cases | `0000-data-audit` | done |
| — | Patient-level split (791 / 114 / 228) | `0001-splits` | done |
| — | Tracer bullet (end-to-end thin thread) | `0002-tracer-bullet` | done |
| E1 | Complete-input baseline, zero fill at test time | `0003-baseline` | done, 3 seeds |
| E2 | Missing-modality evaluation, all 15 patterns | `0004-missing-eval` | done |
| E3 | Modality dropout (random pattern per sample) | `0005-strategies` | done, 3 seeds |
| E4 | Dropout plus 4 presence channels | `0005-strategies` | done, 3 seeds |
| E3b | Exposure: half of the samples complete | `0007-confirmation` | done, 3 seeds |
| — | Multi-seed confirmation and the test opening | `0007-confirmation` | done |
| — | Error analysis (descriptive, exploratory) | `0008-error-analysis` | done |
| — | Thesis build (tables, figures, numbers from `results/`) | `0009-thesis-build` | built |
| E8 | Distillation from E1 on the E3 base | `0010-complete-cost` | chosen; seeds 43, 44 in progress |
| E9 | Complete-input fine-tune of E3 (8,000 iterations) | `0010-complete-cost` | pilot only, not chosen |
| E3x | E3 trained 8,000 more iterations with dropout (control for E9) | `0010-complete-cost` | pilot only, not chosen |
| E5–E7 | Reduced labels, self-supervised, cross-dataset | — | optional, not started |

**Model.** MONAI residual 3D U-Net, channels 32–64–128–256–320, 128³ patches, batch 1, lr 1e-3 with warm-up and cosine decay, Dice + BCE loss on the three overlapping regions, 40,000 iterations, gradient clipping at 12, float32 (float16 overflowed, see ADR 0002 and spec 0003). Sliding-window inference, overlap 0.5. Peak memory about 1.1 GB.

## How the study guards against bias

- **Public preregistration.** Hypotheses, decision rules, margins and code are frozen in git tags before the test fold is read: [`prereg-v1`](https://github.com/Noman-Nom/missing-modality-glioma-segmentation/releases/tag/prereg-v1) (7 Nov 2026) and [`prereg-v2`](https://github.com/Noman-Nom/missing-modality-glioma-segmentation/releases/tag/prereg-v2) (9 Dec 2026).
- **A sealed test fold.** Test evaluation refuses to run unless the protocol, config, checkpoint and split hashes equal those of the validation run (`--open-test` plus the gate in `common/evaluation.py`).
- **Verdicts written by code.** Words like `supported`, `equivalent`, `cost`, `inconclusive` come from fixed rules in the scripts.
- **Paired statistics on the same patients.** Wilcoxon signed-rank with Holm correction, Friedman across patterns, 95% bootstrap CIs (10,000 resamples), equivalence margin 0.015 Dice, and a seed-agreement check (a disagreeing seed turns a claim into `split`).
- **Reproducibility.** Every run logs its git commit, config hash, library versions, GPU and seed. Analyses rerun byte for byte; an independent Kaggle re-scoring printed `proof PASS`.

## Data

- **BraTS 2023 GLI training release**: 1,251 cases, 1,133 patients, labels 0 background, 1 necrosis, 2 oedema, 3 enhancing tumour. Validation release (219 cases) has no masks. Download it yourself under its terms.
- **MSD Task01_BrainTumour**: development only. It may share cases with BraTS, so no cross-dataset test is called external validation.
- **Split**: fixed by code at the patient level, seed 42, in [`data/splits/splits.csv`](data/splits/splits.csv). 118 patients have two time points, so a case-level split would leak.
- **No MRI in git.** Volumes, masks and derived images never enter the repository; a pre-commit hook blocks them. Sources, licences, hashes and audit findings: [`data/DATA.md`](data/DATA.md).

## Setup

Requires Linux, Python 3.12, an NVIDIA GPU with at least 4 GB (development used a Quadro T2000 Max-Q; full training used Kaggle Tesla T4s, see ADR 0002), [uv](https://docs.astral.sh/uv/), and for writing XeLaTeX, biber and latexmk.

```bash
git clone https://github.com/Noman-Nom/missing-modality-glioma-segmentation.git
cd missing-modality-glioma-segmentation
git config core.hooksPath .githooks          # pre-commit hook: blocks secrets, MRI and large files

# The venv lives off the repo drive (ADR 0001; needed on NTFS)
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/qarar-research
export UV_LINK_MODE=copy
uv sync                                       # installs the versions pinned in uv.lock

export BRATS_TRAIN_DIR=/path/to/ASNR-MICCAI-BraTS2023-GLI-Challenge-TrainingData
```

Pinned versions (ADR 0001): Python 3.12, torch 2.14.1+cu130, MONAI 1.6.1, NiBabel 5.4.2, SciPy 1.18.1, pandas 3.1.0.

## Reproducing the pipeline

Run from the repo root. Each script's docstring holds its exact command line, and each full run has a step-by-step Kaggle runbook (`KAGGLE.md`) in its folder.

```bash
# E0 data audit and the split check
uv run python experiments/0000-data-audit/audit.py --train <train dir> --val <val dir>
uv run python experiments/0000-data-audit/summarize.py
uv run python experiments/0001-splits/check_splits.py

# E1 baseline (cache, train, evaluate, check)
uv run python experiments/0003-baseline/preprocess.py
uv run python experiments/0003-baseline/train.py --seed 42
uv run python experiments/0003-baseline/check_baseline.py <run dir>

# E2 missing-modality evaluation (val; test only through the gate)
uv run python experiments/0004-missing-eval/evaluate.py --run <run dir> --fold val
uv run python experiments/0004-missing-eval/analyse.py --eval <eval dir>
uv run python experiments/0004-missing-eval/check_eval.py <eval dir> --run <run dir>

# E3, E4, E3b: the same train and evaluate scripts with a strategy config
#   experiments/0005-strategies/e3.toml, e4.toml, experiments/0007-confirmation/e3b.toml
uv run python experiments/0007-confirmation/compare_seeds.py --fold val
uv run python experiments/0007-confirmation/check_confirmation.py

# Error analysis
uv run python experiments/0008-error-analysis/error_analysis.py --fold val

# Complete-input cost follow-up
uv run python experiments/0010-complete-cost/train.py --config experiments/0010-complete-cost/e8.toml --seed 43 --out <dir>
uv run python experiments/0010-complete-cost/select.py
uv run python experiments/0010-complete-cost/compare_v2.py --fold val

# Rebuild every thesis table, figure and number from results/
uv run python experiments/0009-thesis-build/build_assets.py
uv run python experiments/0009-thesis-build/check_thesis.py
```

Runbooks: [`0003-baseline/KAGGLE.md`](experiments/0003-baseline/KAGGLE.md), [`0004-missing-eval/KAGGLE.md`](experiments/0004-missing-eval/KAGGLE.md), [`0005-strategies/KAGGLE.md`](experiments/0005-strategies/KAGGLE.md), [`0007-confirmation/KAGGLE.md`](experiments/0007-confirmation/KAGGLE.md), [`0010-complete-cost/KAGGLE.md`](experiments/0010-complete-cost/KAGGLE.md). A clean-clone reproduction of the thesis assets is in [`0009-thesis-build/REPRODUCE.md`](experiments/0009-thesis-build/REPRODUCE.md).

`results/` is not in git (it holds patient-level outputs). It is moved as one private archive with `pack_results.py` and `unpack_results.py`. Model weights are not published.

## Tests and checks

```bash
uv run pytest -q              # fast tests (about 1,260; slow ones skipped)
uv run pytest -m slow -q      # slow and GPU tests
uv run ruff check .           # lint
```

The fast suite covers data loading, split leakage, metrics on toy cases with known answers, determinism, resume after a crash, the test-fold gate and every guard. Each experiment also ships its own `check_*.py`. CI ([`.github/workflows/ci.yml`](.github/workflows/ci.yml)) runs lint and tests and builds the LaTeX documents.

## Writing

```bash
cd writing/proposal && latexmk -xelatex proposal.tex    # 7-page proposal
cd writing/thesis && latexmk -xelatex main.tex          # thesis draft (final.tex for the final build)
cd writing/summary && latexmk -xelatex work-summary.tex # 6-page work summary
```

Thesis chapters never contain a typed result number: they pull tables, figures and `\result{}` macros generated from `results/`. British spelling, XeLaTeX, biblatex + biber. The 19 entries in `writing/refs.bib` are **not yet verified**. Conventions: [`writing/AGENTS.md`](writing/AGENTS.md).

## Repository map

```
experiments/      experiment code; shared code only in experiments/common/
  common/         data, missing patterns, metrics, model, training loop, strategies, evaluation, stats
  NNNN-name/      one folder per experiment (config, scripts, check, KAGGLE.md runbook)
data/             DATA.md and the committed split; MRI is never committed
results/          generated outputs (not in git)
writing/          proposal, thesis, work summary, refs.bib; tables/ and figures/ are generated
tests/            pytest suite
docs/             scope, specs, ADRs, literature notes, reviews, setup handoffs
context/          project overview, progress tracker, original draft
.claude/          AI workflow skills; AGENTS.md and CLAUDE.md hold the rules for AI tools
app/              reserved, no demo planned
```

## Documentation and decisions

- **Specs** (build spec, checks, rationale): [`docs/specs/thesis/`](docs/specs/thesis/), 0001 tracer bullet to 0009 complete-input cost.
- **Architecture decisions**: [ADR 0001](docs/architecture/decisions/0001-python-environment.md) uv, PyTorch and MONAI; [ADR 0002](docs/architecture/decisions/0002-kaggle-t4-training.md) training on Kaggle T4; [ADR 0003](docs/architecture/decisions/0003-paper-search-and-download.md) paper search.
- **Literature**: [`docs/literature/`](docs/literature/), 52 papers read; [`review-notes.md`](docs/literature/review-notes.md).
- **Code reviews**: [`docs/reviews/`](docs/reviews/).
- **Progress**: [`context/progress-tracker.md`](context/progress-tracker.md), [`docs/whats-built.md`](docs/whats-built.md), [`CHANGELOG.md`](CHANGELOG.md).
- **Contributing**: [`CONTRIBUTING.md`](CONTRIBUTING.md) (Conventional Commits, branch prefixes).

## Working with AI agents

The rules for any AI tool live in [`AGENTS.md`](AGENTS.md) (`CLAUDE.md` imports it): reproducibility, read-only raw data, no leakage, no invented citations, no fabricated or rounded-up results, and an ADR before any new tool or dataset. Workflow skills (scope, architect, develop, check, test, debug, document, sync, audit) are in [`.claude/skills/`](.claude/skills/).

## Roadmap

1. Train and score E8 seeds 43 and 44 (about 27 GPU hours).
2. Validation comparison, pin, preflight, then the single `prereg-v2` test look of E8 and its tables.
3. Verify the bibliography.
4. Write the thesis prose (methods, results for RQ1 and RQ2, discussion, conclusion).
5. RQ3 and RQ4 only if time allows; otherwise future work.
6. A journal manuscript, with submission targeted before June 2027.

## Limitations

- One dataset (BraTS 2023 GLI) and one architecture; no external validation.
- A missing sequence is simulated by zeroing a channel; real missing data may differ.
- The follow-up study is a second look at a test fold opened once before; it is preregistered separately for that reason.
- No licence file yet, so default copyright applies. The BraTS data keeps its own terms.
