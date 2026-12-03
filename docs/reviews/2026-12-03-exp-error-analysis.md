# Review, exp/error-analysis, 2026-12-03

**Reviewed by**: Sonnet 5.5 (author on Sonnet 5.5, reviewed in a fresh context)
**Scope**: 13 files plus 8 untracked generated files, branch vs main
**Verdict**: Approve with nits

## Summary
The branch adds the error analysis experiment (`experiments/0008-error-analysis/`) with its tests, the frozen val cut points and the generated tables. I traced the statistics, the test fold guard, the failure, empty truth and disagreement definitions, subject ID handling, byte equal output and the LaTeX output against the spec. I found no blocker and no major problem. The remaining findings are small input checks and wording points. I ran `tests/test_error_analysis.py` (118 passed in 67 seconds) and `ruff` (clean), and compiled the two pgfplots files through a scratch stub: they fit the text width and show no errors.

## Minor
### 🟡 `true_ml` is not checked for NaN or against `gt_empty`, `experiments/0008-error-analysis/error_analysis.py:124` and `:181`
**Problem**: `eval_problems` checks NaN in `dice` and `hd95_mm` only. `groupby().nunique()` ignores NaN, so a NaN `true_ml` passes AC-1 and AC-2. The comparison across evals (`np.abs(...) > tol`) is also False for NaN. In `size_bin` (line 324), a NaN falls through both comparisons and lands in `large`. Nothing checks that a `gt_empty` row has `true_ml` of 0.
**Why it matters**: On the real sealed evals this cannot happen today, but a damaged input would be binned silently instead of refused, which is the opposite of the AC-1 intent.
**Suggested fix**: Add a NaN check on `true_ml` to `eval_problems`, and optionally refuse a non empty case with `true_ml` at or below 0.

### 🟡 Row count check does not prove a full grid per subject, `error_analysis.py:129`
**Problem**: The rules are: row total equals n x 15 x 3, no duplicate key, all 15 patterns present, regions are a subset of WT, TC, ET. A file with one subject missing a region row and another with an extra row for a different region still cannot pass the duplicate rule, so the real gap is small. A subject with fewer rows would need another subject to have more, which duplicates a key. In practice this is covered, but the logic relies on that reasoning and nothing states it.
**Why it matters**: Low. If it ever failed, the pivot in `level_values` would yield NaN silently.
**Suggested fix**: Assert that every (subject, region) has exactly 15 patterns, or add a comment with the argument.

### 🟡 `cutpoints.json` can be written by a run that later fails, `error_analysis.py:626`
**Problem**: On the val run the file is written before the tables and the AC-6 count check. If the count check then raises, `run.json` says `failed` but `cutpoints.json` is already on disk.
**Why it matters**: A rerun finds it equal and carries on, so no wrong number can result. It is only untidy: a failed run leaves a file that looks frozen.
**Suggested fix**: Write `cutpoints.json` after the count check passes, just before the CSVs.

## Nits
- ⚪ `error_analysis.py:603` to `:618`, `run.json` goes to `running` after the inputs are read and checked, not "before any computation" as AC-15 says. This is deliberate (refusals must write nothing) and tested, so word it that way in the spec.
- ⚪ `error_analysis.py:313` to `:319`, the guard checks git state, then reads the file, then recomputes val. A change in that window is not caught. Not realistic for a single human run.
- ⚪ `make_table.py:152`, `f"{x:+.3f}"` gives an ASCII hyphen for negatives, which LaTeX text mode draws as a short hyphen. Wrap the number in math mode if the typography matters.
- ⚪ `error_analysis.py:363`, the index matrix is rebuilt for every (region, level, bin). The result is the same for every level because the seed is fixed, so it is correct, only repeated work.
- ⚪ `error_analysis.py:394`, a seed averaged Dice that is mathematically 0.5 but lands at 0.49999999 in floating point counts as a failure. The spec allows this, and `n_fail_any_seed` helps. Worth one sentence in the Results chapter.
- ⚪ `make_table.py:294`, in the figure both the legend and the y axes are placed by hand (legend under the middle panel, no shared y axis). Fine for now, check it in the chapter layout.

## Strengths
- The test fold guard is strict and fail safe. It needs the file to exist, to be tracked, to have no staged or working tree change against HEAD, and to equal a fresh val computation. Any git error counts as a refusal. `git_commit` is never compared. The only write of `cutpoints.json` is behind `fold == "val"`, `out is None` and `status == "absent"`, so the test fold and `--out` runs cannot write it. The test run reads its numbers from the file, not from the fresh computation. Tests cover untracked, staged, dirty, committed but different, corrupt, other val evals and a different commit.
- The statistics follow the spec: terciles and P90 with linear `quantile` on non empty val subjects at pattern 1, `n_fail_any_seed` and `all_seeds_empty` from raw per seed values (not from the mean), strict and non strict boundaries as specified, one shared index matrix per bin used for all four comparisons, first minus second diffs, and empty cases routed only to `empty_truth` with the AC-6 sum enforced at run time and again by the check.
- Subjects stay text, ties sort by text, and `worst.csv` is never read by `make_table.py`. The check scans generated writing files for each subject as a whole token and the whole of `writing/` for a full case ID. The untracked generated figure files I read hold only aggregates.
- Byte equal output is checked by the check script itself with a fresh `--out` run and with `make_table.py` on both runs. Rows have a fixed order and floats a fixed format.
- LaTeX output escapes every special character once (tested), uses a bare `tikzpicture` with no caption, and compiled cleanly in my stub.

## Test coverage
Strong. 118 tests cover every refusal in AC-1, AC-2, AC-4, AC-5 and AC-15, the boundary cases (Dice 0.5, value on a cut point), the count invariant with empty cases, the claim verdict words, one seed failures, the check script on val and test, the seal and the import rule. The only untested logic is the small input gaps listed under Minor (NaN `true_ml`, skewed per subject grid).
