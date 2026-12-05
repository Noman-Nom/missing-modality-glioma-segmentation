# 0008. Verify: thesis writing and reproducibility package

Run from the repo root. Each step names the AC it proves.

1. [x] `uv run pytest -q tests/test_thesis_build.py` passes; `uv run ruff check .` is clean. (AC-1 to AC-5, AC-8 to AC-10, AC-13)
2. [x] `uv run python experiments/0009-thesis-build/build_assets.py` exits 0; run it twice and compare `sha256sum writing/tables/* writing/figures/*`: equal. (AC-1, AC-2, AC-3)
3. [x] `uv run python experiments/0009-thesis-build/check_thesis.py` prints `PASS`. Edit one byte of a generated table: it prints a `FAIL:` line naming that file. Rebuild to restore. (AC-9)
4. [x] `cd writing/thesis && latexmk -xelatex main.tex` exits 0. Move `writing/tables/0009-numbers.tex` aside: `main.tex` still builds and shows a `MISSING:` box; `latexmk -xelatex final.tex` fails naming the number. Restore it. (AC-6, AC-7)
5. [x] `grep -L '^% RQ: ' writing/thesis/chapters/*.tex` prints nothing. (AC-8)
6. [x] On the skeleton (no prose, no citations) `check_thesis.py --final` prints `PASS`. In a scratch copy, add `TODO`, `[CITE?]`, `\cite{menze2015}` (unverified today) and a bare `0.916` to one chapter: `--final` prints a `FAIL:` for each, and without `--final` they are `WARN:` lines and the exit is 0. (AC-10)
7. [x] Pack twice: `pack_results.py --out /tmp/a.tar.bin` and `--out /tmp/b.tar.bin` give the same `sha256`; `tar -tf` shows no `checkpoints/` and no `.pt`. (AC-4)
8. [x] `unpack_results.py` into a scratch `--results` folder with the right hash exits 0; with one wrong hex digit exits 1. (AC-5)
9. [x] CI `thesis-draft` job is green on the branch. (AC-11)
10. [x] Every `script` in `assets.toml` has basename `make_table.py`, and `grep -n -- '--open-test\|--rerun-reason' experiments/0009-thesis-build/assets.toml` prints nothing. (AC-13)
11. [x] `main.tex` has `\newif\ifrussianabstract`, left false (no `\russianabstracttrue`), and inputs `chapters/00-abstract-ru.tex` only when it is true; `chapters/00-abstract-ru.tex` holds only its tag and a comment. (AC-14)
12. [x] The clean clone run (2026-12-05, run by Claude at the human's request) of `REPRODUCE.md` is recorded with date, commit and archive `sha256`. (AC-12)

Verified 2026-12-05 by `/check verify`: all 12 steps PASS. CI run 47515805482 on `6a4c62c`: writing-pdf, thesis-draft and python green.
