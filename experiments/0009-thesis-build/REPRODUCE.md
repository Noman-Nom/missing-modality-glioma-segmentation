# Rebuilding the thesis from a clean checkout

This file is spec 0008, AC-12. It shows how you can rebuild every table, figure and number in the thesis from a fresh clone plus the private results archive. The build only runs `make_table.py` on saved run outputs. It trains nothing and evaluates nothing (AC-13).

**Nothing here is a result.** The record table at the end lists each clean clone run.

## What you need

- Linux, `git`, `uv`, `latexmk`, XeLaTeX and biber (the TeX Live packages listed in the `thesis-draft` job of `.github/workflows/ci.yml`).
- The `kaggle` command line tool, signed in with an account the private dataset is shared with.
- The archive hash, from the record table below.

## Part 1: pack and upload the archive (once, on the laptop that holds `results/`)

Packing reads only `results/`, which git does not track, so any checkout of this repo with `experiments/0009-thesis-build/` works.

```bash
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/qarar-research UV_LINK_MODE=copy
mkdir -p ../kaggle-thesis-results
uv run python experiments/0009-thesis-build/pack_results.py --out ../kaggle-thesis-results/thesis-results.tar.bin
# it prints the sha256 and the size in bytes: write both in the record table below
kaggle datasets init -p ../kaggle-thesis-results     # then set title and id (muhammadnomanned/brats-thesis-results)
kaggle datasets create -p ../kaggle-thesis-results   # private unless you pass --public; never do that
```

The archive holds no weights and no images, but it does hold case IDs with their per case scores. Check on Kaggle that the dataset says private, and write that in `data/DATA.md`.

## Part 2: the clean clone run

Run this in a new folder, not in your working checkout.

```bash
git clone --branch feat/thesis-build <repo url> thesis-check && cd thesis-check   # drop --branch once merged
export UV_PROJECT_ENVIRONMENT=$HOME/.venvs/qarar-research UV_LINK_MODE=copy
uv sync --frozen
kaggle datasets download muhammadnomanned/brats-thesis-results -p ../thesis-archive --unzip
uv run python experiments/0009-thesis-build/unpack_results.py --archive ../thesis-archive/thesis-results.tar.bin --sha256 <sha256 from the record table>
uv run python experiments/0009-thesis-build/build_assets.py
uv run python experiments/0009-thesis-build/check_thesis.py
cd writing/thesis && latexmk -xelatex final.tex
```

`check_thesis.py` should print `PASS`, and `final.pdf` should appear in `writing/thesis/`. `--unzip` matters: Kaggle serves the dataset as a `.zip`, and the `.tar.bin` inside it is the archive.

Two notes:
- The env vars reuse your shared venv. If you want a truly separate venv for this check, point `UV_PROJECT_ENVIRONMENT` at a new folder.
- After a failed final build, latexmk may not see a new numbers file. Rebuild with `latexmk -g -xelatex final.tex`.

## Record

Fill one row per clean clone run. The hash is the one `pack_results.py` printed for the uploaded archive.

| Date | Commit | Archive sha256 | Size (bytes) | `check_thesis.py` | Final PDF |
|---|---|---|---|---|---|
| 2026-12-05 (run by Claude at the human's request) | `6a4c62c` | `7c6cce9c8799b1e4ef91aae743f0bf54a4314535bfef3d23945d4b1757e7a0ce` | 94597120 | `PASS` (exit 0) | `final.pdf`, 12 pages, latexmk exit 0 |
