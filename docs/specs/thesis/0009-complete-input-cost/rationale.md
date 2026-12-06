# 0009. Rationale

## Context

> ⚠️ Premise note: a two model router already removes the cost with no training: use E1 when all four sequences are present, and E3 otherwise. At inference you always know which sequences you have, so the router is a real option. A single model remedy is worth building only as one model to ship and maintain, and perhaps a better incomplete score. This spec keeps the router as a descriptive reference row (AC-18), so the thesis never claims the remedy is the only fix.

> ⚠️ Premise note: the test fold was opened on 2026-12-02 under `prereg-v1`, and the cost this feature attacks was seen there. Spec 0006 allows no amendment after the opening (its AC-22 and AC-31), so this is a new protocol for new arms, not a change to the old verdicts.

The confirmation study (spec 0006) found, on the test fold with 228 subjects and 3 seeds, that dropout costs accuracy on complete input for TC and ET: E3 minus E1 is minus 0.025 (TC) and minus 0.021 (ET), and E4 minus E1 is minus 0.026 and minus 0.025, all labelled `cost` with 3 of 3 seeds agreeing. WT is `equivalent`. The exposure arm E3b, half of training on complete input, did not fix it (H4 `not supported` on all regions). On val, with 114 subjects, the same contrasts read `inconclusive` for TC and ET, around minus 0.009, with CIs about 0.03 wide. So val sees the direction but cannot size it well.

The literature review found no paper with an arm trained without dropout, so none measures this cost directly, but two designs keep complete input in every training step (Shen and Gao 2019, review note 3.28, and CCSD, review note 3.35), and several use a complete input teacher with distillation. That suggests the cost is expected, and that distillation is the usual answer. Neither paper is in `refs.bib` yet, so the thesis cannot cite them until verified.

One more fact shapes the design: E3 and E4 picked their last checkpoint (iteration 40000) on all 3 seeds, while E1 peaked at 36000 on two seeds. The dropout models may still have been improving, so part of the cost could be too little training, not dropout itself.

The forces are: 30 h of Kaggle T4 quota a week, about 0.62 s per iteration, a 12 h session limit, one person, a journal submission before June 2027, the rule that a new experiment is a new folder that shares code only through `common/`, and a set of sealed files whose hashes pin the `prereg-v1` record and the thesis build.

## Options considered

### Option 1: Distillation only (E8), 3 seeds

Train E3 again with a frozen E1 teacher on the complete patch, at 3 seeds, then preregister and look at test.

**Pros**:
- The standard answer in this literature, easy to explain.
- One arm, one table family.

**Cons**:
- About 30 h for 3 seeds before knowing whether it helps at all.
- Leaves open whether more training alone would do the same.

### Option 2: Fine tune only (E9), 3 seeds

Continue each E3 model on complete input only for a fifth of its training, at a tenth of the learning rate.

**Pros**:
- Cheap: about 2.5 h per seed, from models that already exist.
- Directly targets complete input.

**Cons**:
- May erase the robustness dropout bought (forgetting), which only the incomplete floor catches.
- Confounded with extra training time unless a control runs beside it.

### Option 3: A val only pilot of E8, E9 and the control E3x at seed 42, then 3 seeds of the winner (chosen)

Train all three once, pick one on val by a rule fixed in advance, give it 3 seeds, preregister, look at test once.

**Pros**:
- Spends about 15 h to learn which remedy deserves 30 h.
- E3x answers the extra training question for the price of a fine tune.
- Selection never touches test.

**Cons**:
- One seed decides the pilot, and val shows the cost only weakly.
- A third new arm name and a selection script to build.

### Option 4: E9 and E3x straight to 3 seeds, pilot only E8

The two cheap arms skip the pilot and run at 3 seeds (about 15 h with evals); only E8 runs a one seed pilot.

**Pros**:
- No one seed filter for the cheap arms.
- About the same quota as Option 3 when E9 wins.

**Cons**:
- Puts at least two arms on test, a wider second look.
- Still needs a rule to decide whether E8 goes on, so the selection step does not go away.

### Option 5: All three arms at 3 seeds, all to test

Train E8, E9 and E3x at 3 seeds each and preregister all of them.

**Pros**:
- No selection step, so no risk of a lucky pilot.
- The richest result for the paper.

**Cons**:
- About 60 h to 70 h of quota, more than two weeks.
- Three arms on test means more lines, and a reader may see a search.

## Rationale

Option 3 fits the forces best. The quota is the binding limit, and the pilot uses it where the information is: one run of each idea tells you which is worth 3 seeds. The control E3x is cheap, and it closes the most likely objection to a fine tune, given that the dropout models were still at their last checkpoint. Option 5 is the most complete, but it doubles the quota and puts three arms on a fold that has already been seen, which weakens the claim that the second look is a confirmation.

The selection rule is written for what val can answer. An equivalence rule on val would fail every candidate, because val CIs are about 0.03 wide against a 0.015 margin. A higher TC and ET score at pattern 1, with a floor on the incomplete patterns, is a comparison val can make even at one seed (Option 4 avoids the one seed filter for the cheap arms, but it widens the second look, which matters more on a fold already seen), and the floor uses the same 0.015 as the cost test so one number keeps one meaning.

Building without touching a sealed file costs some duplication (a second gate and a second compare), but it keeps the `prereg-v1` record, its verdicts, its pinned hashes and the clean clone build exactly valid. Moving `PREREG_TAG` in the sealed `common/evaluation.py` would have been less code, but it would repin every hash and make the old record impossible to check again.

Distillation through a soft label inside a batch hook keeps the shared loss code unchanged. Because BCE is linear in its target, the BCE half of the loss with the mixed label equals `(1 - alpha)` times the label loss plus `alpha` times the distillation loss, so it is a standard distillation for that half. The Dice half on a soft target is a soft Dice, which MONAI supports.

## Amendment 2026-12-06: four build choices

The dated record and the changed criteria live in `index.md`, AC-21. This section holds only the options weighed. When it was written no pilot number, no `selection.json` and no stored `compare_hash_v2` existed.

- **Build step 4 before the pilot.** Chosen: keep it, record the new order. Runner up: hold step 4 back until after `select.py`, as the first order said. Building it early costs nothing in rigour (it reads no pilot data and refuses without `selection.json`) and freezes more of the protocol before any new number exists.
- **Where X comes from.** Chosen: `chosen` in the committed `experiments/0010-complete-cost/selection.json`. Runner up: a `--arm` flag on `compare_v2.py`, which lets a person pick the arm by hand after seeing numbers. A file in git leaves one source and a history.
- **The seeds 43 and 44 rows.** Chosen: one row per contrast with seed `43+44`, the two unselected seeds averaged per subject. Runner up: report seeds 43 and 44 as two separate rows only, which `per_seed.csv` already does; the averaged row adds the one view free of selection bias, in the same form as the 3 seed estimate.
- **What joins the v2 seal.** Chosen: every file the comparison guards read that neither seal covered: `check_complete_cost.py`, `0003-baseline/check_baseline.py` (`BEST_SCORE_MIN`), the two base configs `0005-strategies/e3.toml` and `0003-baseline/config.toml`, and `selection.json`, appended last. Runner up: add only `check_complete_cost.py`, which leaves the 0.60 floor, the expected configs and X editable after the tag. A `selection_sha256` field in the compare `run.json` was weighed and dropped: sealing the file covers it with one mechanism. `make_table.py` stays out, as the `prereg-v1` tables script does: its verdict words come from `verdict.txt`, so it cannot change a label.
