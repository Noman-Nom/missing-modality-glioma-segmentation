# 0008. Rationale: thesis writing and reproducibility package

## Context

> Premise note: the scope row joins two things, writing the chapters and a package that rebuilds the numbers. Prose writing is not a buildable task with acceptance criteria; it runs for months, chapter by chapter. This spec builds the infrastructure the chapters stand on (manifest, build, check, template free skeleton, archive). Prose is drafted later on `write/` branches, gated by `check_thesis.py --final`.

> Premise note: the university template, page limit, Russian abstract need and deadline are unknown (waiting on the supervisor). The design must not block writing on them. The engineer chose to proceed with every recommended option on 2026-12-05 without a question round; each pick below is recorded so it can be overridden.

All experiments the thesis needs for RQ1 and RQ2 are finished: E1 (spec 0003), E2 (spec 0004), the confirmation study with its one test opening (spec 0006), and the error analysis (spec 0007). Six `make_table.py` scripts write LaTeX tables and pgfplots figures into `writing/tables/` and `writing/figures/`, both gitignored since 2026-12-05. Each script is run by hand with its own run folder argument. Nothing records which run folder fed which table, and nothing stops a number being typed into prose by hand, which the root rule "no manual copy of results" forbids.

`results/` is 2.5 GB, almost all of it 30 `.pt` checkpoints. The CSV and JSON outputs the tables read are a few MB. `results/` is gitignored and holds subject IDs with per case scores, derived from BraTS data whose terms are still "to confirm" in `data/DATA.md`. Kaggle is already the project's GPU and private storage service (ADR 0002), and Kaggle unpacks or renames compressed uploads (the `.tar.bin` lesson in `data/DATA.md`).

The scope's done when line is: the thesis builds from generated tables and figures, and a clean checkout reproduces them. A journal submission is planned before the June 2027 defence, and must not disagree with the thesis. CI today builds only the proposal, with a `sed` font patch.

## Options considered

### Option 1: Hand run scripts plus a checklist
Keep running each `make_table.py` by hand; a `REPRODUCE.md` lists the commands; numbers in prose are typed with care.
- Pros: nothing to build; writing starts today.
- Cons: run folders live only in a document that can drift; typed numbers break the reproducibility rule; no check catches a stale table.

### Option 2: One manifest, one build, a template free skeleton, a private archive (chosen)
`assets.toml` pins every generator and every in text number; `build_assets.py` rebuilds all into staging and copies only on full success; `check_thesis.py` byte compares; chapters are template free; outputs travel as one deterministic tar.
- Pros: one source per number; staleness is caught; the template is a two file swap; the paper reuses the manifest.
- Cons: about a week of build; prose writing goes through macros; the archive is private, so outside readers need access granted.

### Option 3: A workflow tool (Make, Snakemake or DVC)
A dependency graph tool rebuilds tables from results, and DVC tracks the results archive.
- Pros: proven tools, incremental rebuilds, DVC versions the data.
- Cons: new infrastructure needs an ADR (root rule); six fast scripts gain nothing from incremental builds; DVC adds a remote to operate for a few MB of CSV.

### Option 4: Commit generated assets, rerun evaluation from checkpoints
Commit tables and figures; reproduction means rerunning evaluation from the weights on a GPU.
- Pros: a clean checkout builds the PDF with no download; reproduction covers evaluation too.
- Cons: reverses the 2026-12-05 ignore decision; 2.5 GB of weights plus the BraTS data are needed to reproduce; hours of GPU time per check.

## Rationale

Option 2 is the only one that enforces the root rule "no manual copy of results" in code: `\result{}` plus the AC-10 lint makes a typed number a build failure, not a reviewer's catch. The manifest replaces the memory of which run folder fed which table, and the staging copy keeps `writing/` all old or all new.

Option 3 was weighed seriously, but six scripts that each take seconds do not need a dependency graph, and the root rule asks for an ADR before any new tool. A 100 line Python script on the existing stack covers it. Option 4 would make reproduction depend on weights and GPU hours, which no examiner will run; rebuilding from saved outputs is the honest, checkable claim, and training reproducibility already rests on logged configs, seeds and commits from specs 0003 to 0006.

Picks made on the engineer's behalf (each the recommended one): shared assets with the later paper (runner up: one spec for both, rejected because the paper's structure is unknown); a neutral template wrapper (runner up: the proposal's two tone style, which may need undoing); rebuild from saved runs (runner up: rerun evaluation); English with a Russian abstract slot off by default (runner up: English only); a private Kaggle dataset for the archive (runner up: a GitHub Release asset, rejected because the repo's visibility is not recorded and the archive holds subject IDs); draft mode CI with font fallback (runner up: no thesis CI); one number per CSV cell, never aggregated in the build (runner up: a numbers script with its own aggregation, rejected because it would duplicate analysis logic outside the sealed scripts); biblatex `numeric-comp` until the template says otherwise (runner up: author year).

## Cross check

A read only cross check on a second model (Sonnet, 2026-12-05) found 28 gaps, mostly unnamed details: the real `make_table.py` arguments and output names, staging and move rules, tar header fields, unpack order, the `\result` and `\resultinput` LaTeX definitions, the citation status parse, the lint scope, a `\protocol` loophole (closed with `[[protocol]]` entries), test overrides (`--repo-root`), and the uv env vars in `REPRODUCE.md`. The engineer had chosen every recommended option, so all recommended fixes were applied to `index.md` the same day.
