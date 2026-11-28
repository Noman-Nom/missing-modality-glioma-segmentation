# The thesis, explained: what it is, what is done, what is left

A plain language guide for learning the project. Written 2026-11-25. It holds no validation or test scores on purpose (see section 6, "Why we hide the scores").

---

## 1. The research in one paragraph

Doctors scan brain tumours (gliomas) with MRI. One MRI exam usually gives **four sequences** (also called modalities), each showing the tissue in a different way: **T1**, **T1ce** (T1 with contrast agent), **T2** and **FLAIR**. A neural network can learn to outline the tumour from these four images. This outlining is called **segmentation**. In real hospitals one or more sequences are often **missing** (the scan was skipped, corrupted, or done with another protocol). A network trained on all four can fail badly when one is absent. This thesis measures **how much** the network gets worse when sequences are missing, and **which training strategy** keeps it working best, in a fair and reproducible way.

Thesis title: *Segmenting Gliomas When Sequences Are Missing: A Controlled Comparison of Training Strategies for Incomplete Multimodal MRI.*

---

## 2. The research questions

| RQ | Question in plain words | Status |
|---|---|---|
| **RQ1** | How much worse is segmentation when 1, 2 or 3 sequences are missing? | Answered on validation (E2). Final answer waits for the test opening. |
| **RQ2** | Which strategy is best: zero fill, modality dropout, or presence indicators? | Models trained. Comparison waits for all 12 models. |
| RQ3 | Does self supervised pretraining or fewer labels help? | Optional, not started. |
| RQ4 | Do results hold on a different dataset? | Optional, may be dropped. |

---

## 3. Key ideas you need

### 3.1 The tumour regions (what we measure)

The tumour is scored as three nested regions, as in the BraTS challenge:

- **WT, whole tumour**: everything abnormal, including swelling (oedema). Best seen on FLAIR.
- **TC, tumour core**: the solid part plus dead tissue. Needs T1ce.
- **ET, enhancing tumour**: the part that lights up with contrast. Needs T1ce.

So you can already guess: without T1ce, TC and ET should suffer most. That is the kind of thing RQ1 tests.

### 3.2 The metrics

- **Dice**: overlap between the predicted outline and the true outline. 1 = perfect, 0 = no overlap. Higher is better.
- **HD95**: the 95th percentile distance (in mm) between the two outlines' edges. Lower is better. If the model predicts nothing at all, we give a fixed worst value of 373.13 mm (the "empty rule").
- **Volume (WT, in mL)**: added in spec 0006, to see whether predicted tumour size matches the true size.

### 3.3 The 15 missing patterns

With 4 sequences there are 2^4 - 1 = **15** non empty combinations. Each one is a "pattern".

- **Pattern 1** = all four present (complete input).
- **Patterns 2 to 15** = 14 incomplete inputs, from "one missing" to "only one left". For example pattern 14 is T1ce only and pattern 15 is T1 only.

At test time we simply blank out the missing channels and see how each model copes, on the **same subjects** for every pattern.

### 3.4 The training strategies (the "arms")

All models are the same 3D U-Net (a standard segmentation network), same data, same 40,000 training steps. Only the strategy changes:

| Arm | Name | What happens during training |
|---|---|---|
| **E1** | Zero fill (baseline) | Always trained on all 4 sequences. At test time a missing one is filled with zeros. |
| **E3** | Modality dropout | Each training sample randomly gets one of the 15 patterns, so the model learns to cope with gaps. |
| **E4** | Dropout + presence | Like E3, plus 4 extra input channels that say which sequences are present (1) or missing (0). |
| **E3b** | Exposure | Like E3, but **half** of the samples are complete and half get one of the 14 incomplete patterns. Added in spec 0006. |

Why E3b? Papers disagree on whether dropout **costs accuracy when all four sequences are present**. E3 sees complete input only 1 time in 15. E3b sees it half the time, so it tests whether more complete input exposure removes that cost.

### 3.5 The experiments (E numbers)

- **E0** data inspection, **E1** baseline, **E2** missing modality evaluation (score E1 on all 15 patterns), **E3/E4** strategies. E5 to E7 are optional extensions.

### 3.6 Data and splits

- Dataset: **BraTS 2023 GLI** training data, 1251 cases.
- Split **by subject**, never by slice or patch, so no patient appears in two folds (this prevents "leakage", where the model has secretly seen a test patient):
  - **train**: 791 subjects (867 cases, 863 usable)
  - **val**: 114 subjects, used to pick the best checkpoint and to compare during development
  - **test**: 228 subjects, **sealed**. Nobody has looked at test results yet. It will be opened **once**, for all models together, at the very end.

### 3.7 Seeds

A **seed** fixes all the randomness of one training run (weights at start, patches drawn, patterns drawn). Two runs with different seeds give slightly different models. If a result appears with seed 42 but not with 43 and 44, it was luck. So spec 0006 trains every arm with **3 seeds: 42, 43, 44**. That is 4 arms x 3 seeds = **12 models**.

---

## 4. The hypotheses (decided before seeing any test result)

| Hypothesis | Plain meaning | Test |
|---|---|---|
| **H1** (RQ1) | Every incomplete pattern is worse than complete input, and *which* sequence is missing matters | Wilcoxon paired test per pattern, Holm correction; Friedman test across the 4 "one missing" patterns |
| **H2** (RQ2) | E3 beats E1, E4 beats E1, E4 beats E3 on incomplete inputs | Paired test on each subject's mean over the 14 incomplete patterns |
| **H3** (cost) | Does dropout (E3, E4) cost accuracy on **complete** input vs E1? | 95% bootstrap interval of the difference, with a margin of 0.015 Dice. Label: `equivalent`, cost, or no clear answer |
| **H4** (exposure) | Does E3b do better than E3 on complete input, without losing on incomplete input? | Both conditions must hold |

A claim counts only if **all 3 seeds** back it. If they do not agree, the verdict says `split`.

### Small words, explained

- **Paired test**: compare two models **on the same subject**, then look at the differences. Much fairer than comparing two averages.
- **Wilcoxon test**: a paired test that does not assume the differences are bell shaped.
- **Holm correction**: when you run 14 tests, some will look "significant" by luck. Holm makes the bar stricter to stop that.
- **Bootstrap confidence interval**: resample the subjects 10,000 times to see how much the average could wobble. The 95% interval is the range it usually stays in.
- **Equivalence margin (0.015 Dice)**: we decide in advance that a difference smaller than 0.015 Dice does not matter in practice. If the whole interval sits inside plus or minus 0.015, the two models are called `equivalent`.

---

## 5. How the work is organised

- **Specs** in `docs/specs/thesis/`: each feature has a written plan with numbered acceptance criteria (AC). Example: spec 0006 is the confirmation study.
- **ADRs** in `docs/architecture/decisions/`: each big decision is written down. Example: ADR 0002 says we train on Kaggle's free T4 GPU, because the laptop has only 4 GB.
- **Experiments** in `experiments/`: one folder each, with scripts and a `KAGGLE.md` that lists the exact steps.
- **Checks**: every run must pass scripts like `check_baseline.py`, `check_eval.py`, `check_strategy.py` before it counts.
- **The `prereg-v1` tag** (2026-11-07): a public git tag that freezes the analysis rules **before** the new models were trained. Anyone can check that the rules came first. This is called **preregistration**.
- **`runs.toml`**: the list of the 12 model runs (one line per arm and seed). The comparison script refuses to run while any line is empty.

---

## 6. Why we hide the scores now

The rule, accepted earlier: no validation Dice or HD95 is shown until step 4, the planned validation compare. The reason: if you peek at numbers while runs are still going, it becomes tempting to change something ("this seed looks bad, let me rerun it"). That would bias the study. So during checks we print only safe facts (seed, commit, GPU, number of resumes) and mask every decimal.

---

## 7. What is done

### Earlier milestones (before this month)

- **Data**: BraTS 2023 GLI checked, channel order and labels confirmed, subject level split committed and tested.
- **Tracer bullet**: a tiny end to end run proved data, model, evaluation and writing all connect.
- **E1 baseline** (spec 0003): U-Net trained on complete input on Kaggle, seed 42.
- **E2 missing modality evaluation** (spec 0004): E1 scored on all 15 patterns on validation. Checked and verified. Test still sealed.
- **E3 and E4** (spec 0005): trained at seed 42, checks passed.
- **Literature review**: 52 papers read (gate needs 50). The closest paper (Cai et al. 2026) already compares these strategies at low resolution, so this thesis became a **full resolution confirmation** plus the new complete input cost question (H3, H4).
- **Spec 0006** written, built, reviewed and frozen with the `prereg-v1` tag.

### Spec 0006, step by step (`experiments/0007-confirmation/KAGGLE.md`)

| Step | What | Status |
|---|---|---|
| 1 | Tag `prereg-v1` and GitHub Release | Done 2026-11-07 |
| 2 | Score the three seed 42 models again with the new scoring code | Done 2026-11-08, all checks pass |
| 3 | Train 9 new models (one Kaggle notebook each, about 9.7 h each) | **8 of 9 done** |
| 4 | Copy back, run checks, validation compare | Waiting for run 9 |
| 5 | Literature gate, pin, preflight, upload test data | Not started |
| 6 | The one test opening (3 notebook versions, about 25 h) | Not started |
| 7 | After the opening: tables, thesis text | Not started |

### Step 3, the 9 trainings

| Run | Arm, seed | Kaggle account | Status |
|---|---|---|---|
| 1 | E1, 43 | yours | Done, all checks PASS |
| 2 | E1, 44 | yours | Done, all checks PASS |
| 3 | E3, 43 | yours | Done, all checks PASS |
| 4 | E3, 44 | yours | Done, all checks PASS |
| 5 | E4, 43 | yours | Done, all checks PASS |
| 6 | E4, 44 | yours | Done, all checks PASS |
| 7 | E3b, 42 | yours | Done, all checks PASS (commit `7df2910`) |
| 8 | E3b, 43 | yours | Done, all checks PASS (commit `36e06f6`) |
| 9 | E3b, 44 | group member `anithussain` | Notebook checked by CLI 2026-11-25 (5 cells, only the seed differs from run 8, T4, one input). First try waited in Kaggle's GPU queue and was cancelled. **Start it again.** |

### What "checking a run" means (what we did for runs 7 and 8)

Example, run 8 (`20261122-231346-e4ca133e`):

1. Kaggle status says `COMPLETE`, and its log shows `check_baseline` PASS and `check_eval` PASS.
2. Download the output to the laptop and copy the run folder into `results/0007-confirmation/`. Then compare sha256 hashes (a file's fingerprint) to prove nothing was damaged: 10 of 10 files matched.
3. Read only safe fields of `run.json`: seed 43, commit `4f19d3d` (the tag), clean tree, Tesla T4, 0 resumes.
4. On the laptop, run `check_eval.py --run` (PASS) and `check_strategy.py --e1` against the E1 model of the **same seed** (PASS: "differs from E1 in the strategy alone"). This proves the only difference between E3b and E1 is the strategy, nothing else.
5. Fill the slot in `runs.toml`, write a line in `context/progress-tracker.md`, commit on `main`.

---

## 8. What is left, in order

1. **Run 9 (E3b seed 44)** on your friend's account:
   - `e3b-seed-44` → **Save Version → Save & Run All (Commit) → Save**. No other change.
   - Check with `kaggle kernels status anithussain/e3b-seed-44` (QUEUED, then RUNNING, then COMPLETE).
   - When COMPLETE, ask the AI to check it like run 8 (against E1 seed 44, `20261110-014951-9c894cc5`).
   - Record `anithussain` in the tracker and in `data/DATA.md` (the "Shared with" line).
2. **Step 4: validation compare** (laptop, no GPU): `check_confirmation.py`, then `compare_seeds.py --fold val`. This is the first time we look at the scores of all 12 models.
3. **Step 5: the gate.** You write `docs/literature/test-gate.md` (status, date, papers read, Cai status, citation search). The AI must not write it. Then the pin, the preflight and uploading the test data to Kaggle.
4. **Step 6: the test opening**, once, for all 12 models, in 3 notebook versions (about 25 h of GPU). After this, no rule may change. A disappointing number stays in the thesis.
5. **Step 7**: tables, figures and thesis chapters, all made by scripts.
6. Before submission: confirm the BraTS data terms allow the private Kaggle copy (`data/DATA.md`).

---

## 9. Short glossary

| Word | Meaning |
|---|---|
| Modality / sequence | One type of MRI image (T1, T1ce, T2, FLAIR) |
| Segmentation | Labelling each voxel (3D pixel) as tumour region or not |
| U-Net | A standard network shape for segmentation: it shrinks the image to understand it, then grows it back to draw the outline |
| Arm | One training strategy in the comparison (E1, E3, E4, E3b) |
| Seed | A number that fixes all randomness of one run |
| Fold | One part of the data split: train, val or test |
| Leakage | When test information sneaks into training, making results look better than they are |
| Preregistration | Fixing the analysis rules in public before seeing results |
| Kaggle | A website that gives free GPU time (30 h a week per account) |
| T4 | The GPU model we use on Kaggle. All runs use it, so hardware is the same for every model |
| Quota | Your weekly GPU hours on Kaggle |
| Commit / tag | A saved version of the code in git / a named, fixed version (`prereg-v1`) |
