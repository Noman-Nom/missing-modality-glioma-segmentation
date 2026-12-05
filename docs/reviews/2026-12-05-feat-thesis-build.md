# Review, feat/thesis-build, 2026-12-05

**Reviewed by**: Sonnet 5.5 (author on Claude)
**Scope**: 38 files, branch vs main
**Verdict**: Approve with nits

## Summary
Adds the thesis skeleton (main/final/preamble, chapters), a manifest driven asset build with staging and atomic-ish move, a deterministic results archive pack/unpack pair, a final-mode checker, a CI draft build job and font fallbacks. The code is careful and defensive (all-or-nothing staging, path checks, manifest hashes). 67 targeted tests pass, ruff is clean, check_thesis.py prints PASS on the working tree. Only minor robustness gaps remain.

## Minor
### 🟡 Final move into writing/ is not atomic, `experiments/0009-thesis-build/build_assets.py:192`
**Problem**: build() moves files one by one with os.replace. If --tables-dir or --fig-dir is on another filesystem, or a move fails midway, OSError is not a BuildError: traceback, and writing/ is left half updated, contradicting the docstring "any error leaves writing/ unchanged".
**Why it matters**: A mixed set of old and new tables could be compiled into the thesis. Default paths share a filesystem, so low risk.
**Suggested fix**: Catch OSError and report it as FAIL, and state in the docstring that only generator and number errors are all-or-nothing (or stage next to the targets).

### 🟡 Extra stale files in writing/tables and writing/figures are not detected, `experiments/0009-thesis-build/check_thesis.py:61`
**Problem**: check_assets compares only files the manifest lists. A table removed from the manifest stays in writing/ unnoticed.
**Why it matters**: AC-9 byte match is meant to prove writing/ equals a fresh build; stale leftovers (including a case ID) outside manifest outputs are only caught for thesis sources.
**Suggested fix**: Report files in writing/tables and writing/figures not in the expected set (ignore .gitkeep), as WARN or FAIL.

### 🟡 Negative value that rounds to zero prints a minus, `experiments/0009-thesis-build/build_assets.py:97`
**Problem**: format_number(-0.0001, 3) gives `\ensuremath{-}0.000`.
**Why it matters**: A reported "-0.000" difference is misleading in a results table.
**Suggested fix**: Decide the sign from the rounded text (drop the minus if all digits are zero).

### 🟡 Unpack can fail midway on file/folder name clash inside the archive, `experiments/0009-thesis-build/unpack_results.py:429`
**Problem**: check_targets does not check that an archive file name is also a parent folder of another member (a and a/b), and OSError from mkdir/write during the write phase leaves a partial result.
**Why it matters**: Breaks the "nothing written on failure" promise for malformed archives. Archives come from the author's own pack, so unlikely.
**Suggested fix**: In read_archive reject a name that is a prefix folder of another member.

### 🟡 Whole archive and all result files held in memory, `experiments/0009-thesis-build/pack_results.py:310`
**Problem**: pack reads every file into a dict; unpack reads the archive blob and all members.
**Why it matters**: Fine for CSVs, but a run folder with large prediction volumes could exhaust RAM on the 4 GB class laptop.
**Suggested fix**: Hash and add files in two streaming passes; note a size limit in the docstring if kept.

### 🟡 check_thesis.py not run in CI, `.github/workflows/ci.yml:45`
**Problem**: CI builds a draft PDF but never runs check_thesis.py (without results/ the asset compare cannot pass anyway). The RQ tag, case ID and manifest guard checks do not need results.
**Why it matters**: A chapter without an RQ tag or with a case ID would only be found locally.
**Suggested fix**: Add a split mode or a CI step running only the results-independent checks.

## Nits
- ⚪ `.github/workflows/ci.yml:3`, `on: [push, pull_request]` runs everything twice for PR branches.
- ⚪ `.github/workflows/ci.yml:41`, astral-sh/setup-uv@v3 is old; actions pinned by tag, not SHA.
- ⚪ `experiments/0009-thesis-build/check_thesis.py:33`, TYPED_NUMBER also flags legitimate prose such as version numbers or "0.05" (only a WARN until --final, then needs \protocol).
- ⚪ `experiments/0009-thesis-build/build_assets.py:59`, comment says "starts a protocol step" but the test is substring match; harmless.

## Strengths
- Staging folder plus listing check (exactly the listed files, no staging path leaked) makes the build reproducible and honest.
- Archive pack is deterministic (fixed mtime, uid, mode, sorted names) and unpack validates hash, names, manifest and clashes before writing.
- Font fallback lives in the .tex files with a regression test; draft vs final mode (box vs PackageError) is simple and sound.
- Chapters carry no typed results; the one number goes through \result.

## Test coverage
67 tests in test_thesis_build, test_thesis_archive, test_ci_workflow, test_writing_fonts pass in 4 s. They use toy trees rather than the real repo. Not covered: cross-filesystem move failure, negative-zero formatting, stale extra files, archive name prefix clash.
