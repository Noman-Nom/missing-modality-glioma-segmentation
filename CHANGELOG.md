# Changelog

Format: Keep a Changelog. One entry per milestone.

## [Unreleased]

### Added
- Repository bootstrap: AGENTS.md system, workflow skills, docs structure, pre-commit hook, CI file.
- E2 missing modality evaluation: the frozen E1 model is scored on all 15 modality patterns for WT, TC and ET, with Dice, HD95, paired statistics, four thesis tables and a run check in `check_eval.py` (see spec 0004).
- Sealed test path for E2: the test fold stays closed behind a code gate until the single joint opening under feature 7. The gate is proven on synthetic cases only, so no test number exists yet (see spec 0004).
- E2 val results from the Kaggle T4 run at `e0c6de1` (114 subjects, seed 42, `check_eval.py` PASS). Mean Dice with all four sequences: WT 0.916, TC 0.885, ET 0.845. Without T1ce: TC 0.422, ET 0.101. Without FLAIR: WT 0.598. These are val numbers from one trained model, not test results.
- Confirmation study: E1, E3 and E4 each trained with seeds 42, 43 and 44, plus a new E3b arm (half of training on complete input), 12 models in all, every one on commit `4f19d3d` on a Kaggle T4. The protocol was fixed by the public tag `prereg-v1`, and a literature gate (`docs/literature/test-gate.md`, 52 papers read) passed before the test opening. Each arm's value per subject is the mean over its 3 seeds, and a claim needs all 3 seeds behind it (see spec 0006).
- The single test opening for features 6, 7 and 14, on pin `62caa5e`: all 12 test evals (228 cases each) pass `check_eval.py`, and `compare_seeds.py --fold test` wrote 18 verdict lines to `results/0007-confirmation/compare-test/`, with the test tables in `writing/tables/`. Verdicts as the scripts wrote them: RQ1 lines H1a and H1b read `agree, supported` in WT, TC and ET. Dropout (E3) and dropout with presence channels (E4) both beat the baseline on incomplete input in all three regions (H2a, H2b, 3 of 3 seeds). E4 does not beat E3 (H2c not supported). With all four sequences present, dropout costs nothing meaningful in WT (`equivalent`, margin 0.015) but has a cost in TC and ET (H3a, H3b). More complete input in training (E3b) does not help (H4 not supported). No line reads `split`. `/check verify` reproduced every output byte for byte and passed on 2026-12-02.
