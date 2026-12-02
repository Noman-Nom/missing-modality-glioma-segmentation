# 0007. Error analysis: rationale

## Context

Feature 11 is done when "each claimed difference has a paired test with its method stated, and failure cases are shown per pattern and region". The confirmation study (spec 0006) already holds the paired tests. `compare-<fold>/summary.csv`, `patterns.csv`, `per_seed.csv` and `volume.csv` give paired Wilcoxon tests with Holm correction, bootstrap CIs and limits of agreement, and `verdict.txt` turns them into H lines. What is missing is the method statement tied to each claim, and the whole error analysis: where the models fail, and why.

The test verdicts raise one question the thesis has to answer. Dropout (E3, E4) is `equivalent` to the baseline in WT at complete input, but has a `cost` in TC and ET (H3). Tumour core and enhancing tumour are the smaller regions. Whether the cost sits in small tumours, in a few failed subjects, or across the board, the verdicts cannot say.

Three forces shape the design:
- **Both folds have been seen.** The val compare ran on 2026-11-28 and the test opening on 2026-12-02. Any new analysis is post hoc. Spec 0006 AC-22 forbids changing any threshold, pattern, region, metric, margin or test, and AGENTS.md says thresholds use validation data only.
- **The seal.** `common/stats.py`, `metrics.py`, `evaluation.py` and the files in `SEALED_FILES` are pinned by `protocol_hash()`. New code cannot live there.
- **What was seen while designing (disclosure, 2026-12-02).** To size the questions, the AI read E1 seed 42 at complete input on both folds: the counts of subjects with Dice below 0.5 (val TC 7, ET 7 of 114; test TC 14, ET 16 of 228), the empty ET counts (val 2, test 7), and the val terciles of `true_ml`. Reading test was a slip, and the engineer was told at the time. No other arm, seed or pattern was read. The terciles and the P90 rule come from val by AC-4. The Dice 0.5 cutoff was offered as a round convention, not tuned to these counts, but it was chosen after they were seen, and the thesis must say so.
- **Tooling and data.** matplotlib is not in `uv.lock`, so a new plotting dependency needs an ADR. pgfplots is installed. `results/` is gitignored. Derived patient images may never enter git.

## Options considered

### Option 1: Extend the confirmation compare

Add the breakdowns to `0007-confirmation/compare_seeds.py` and its tables.

**Pros**: one script, one output folder, and reuse of the averaging code.

**Cons**: `compare_seeds.py` is in `SEALED_FILES`. Editing it moves `compare_hash`, so the test outputs could no longer be reproduced at the pin. It mixes exploratory numbers into the folder that holds the confirmatory verdicts.

### Option 2: A separate descriptive analysis, val first, then test (chosen)

A new `experiments/0008-error-analysis/` reads the sealed evals through the compare manifests, freezes cut points on val in a committed file, and runs once on test. Descriptive only.

**Pros**: no sealed file moves. Cut points provably come from val. Exploratory outputs live apart from the verdicts. No new dependency.

**Cons**: it redoes the seed averaging in new code (AC-2 checks it against the same rule). The val and test steps add a commit in the middle. The per bin CIs are wide.

### Option 3: Exploratory tests as well

Option 2, plus paired Wilcoxon tests per size bin and per pattern in their own Holm family, labelled exploratory.

**Pros**: gives a reader a sense of which differences are larger than noise.

**Cons**: new p values after both folds were seen invite them to be read as findings. The multiplicity is large (4 comparisons × 3 regions × 2 levels × 3 bins). The bootstrap CIs already show the size of the noise.

### Option 4: Test only

Run the breakdowns straight on the 228 test subjects, with cut points chosen there.

**Pros**: one run, the largest n.

**Cons**: cut points picked by looking at test break the rule that thresholds use validation data only. A reviewer cannot tell a tuned bin from a fixed one.

## Rationale

Option 2 is the only one that keeps both the seal (spec 0006 AC-22, `SEALED_FILES`) and the rule that thresholds come from val. The engineer chose descriptive only over Option 3: once both folds are seen, CIs show the uncertainty without adding claims. Val terciles give equal bins by construction and need no outside source. The engineer also fixed the Dice 0.5 failure cutoff and the val P90 HD95 rule before any analysis run (see the disclosure in Context on what was seen first). pgfplots avoids an ADR and keeps the thesis fonts. The committed `cutpoints.json` plus a check against a fresh val computation is what makes "frozen on val" provable rather than promised.

The engineer picked each of these in the design conversation of 2026-12-02: fold order, analyses, no p values, pgfplots, val terciles, Dice below 0.5, seed averaged values, no overlays, the P90 rule, 10 worst kept in results only, the claim map, and the committed cut point file.

### Small calls made at write time

These two change the data model the engineer confirmed, and were named to the engineer when the spec was presented:
- `empty_et.csv` became `empty_truth.csv`, covering every region (reason below).
- `worst_summary.csv` was added, because `worst.csv` holds subject IDs and stays in `results/`. The thesis needs a table without IDs.

The other calls:

- **`empty_truth` covers every region, not only ET.** Test has 1 empty TC case as well as 7 empty ET cases (spec 0004). One file with a `region` column keeps AC-6 true everywhere. The runner up was an ET only file, which would leave the empty TC case nowhere.
- **The diff rows follow the H comparisons** (`E3-E1`, `E4-E1`, `E4-E3`, `E3b-E3`), so each breakdown lines up with a verdict line. The runner up was every pair, which adds rows no claim uses.
- **The bootstrap settings are read from `0004-missing-eval/config.toml`**, not copied, so they can never drift from the confirmatory CIs. The runner up was constants in the new script.
- **`incomplete` is the per subject mean over patterns 2 to 15**, the same level the H2 lines use. The runner up was per pattern strata, which multiplies every table by 14.
