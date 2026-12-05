# writing/

## Chapter map
- `proposal/proposal.tex` is the 7 page proposal (Option B two-tone journal style, burgundy #7A1F3D, all RQs). Build: `cd writing/proposal && latexmk -xelatex proposal.tex`.
- `tracer/tracer.tex` is the tracer bullet stub; it only shows a generated table builds. Build: `cd writing/tracer && latexmk -xelatex tracer.tex`.
- `tables/` holds LaTeX tables written by `experiments/*/make_table.py`. Never edit them by hand.
- `thesis/` is the thesis (spec 0008). Build: `cd writing/thesis && latexmk -xelatex main.tex` (draft: a missing asset shows a `MISSING:` box) or `final.tex` (final: a missing asset stops the build). All packages, fonts and layout live in `main.tex` and `preamble.tex` only, so the university template (still unknown, ask) replaces just those two files.
- Fonts: a document CI builds asks for Times New Roman or Arial only inside `\IfFontExistsTF` with a Liberation fallback (the runner has no Microsoft fonts); `tests/test_writing_fonts.py` checks it.
- Chapters in `thesis/chapters/`. The first line of each is its RQ tag, checked by `check_thesis.py`:

  | File | Content | First line |
  |---|---|---|
  | `00-abstract.tex` | abstract | `% RQ: RQ1, RQ2` |
  | `00-abstract-ru.tex` | Russian abstract slot, off (`\ifrussianabstract`) until the supervisor confirms it | `% RQ: RQ1, RQ2` |
  | `01-introduction.tex` | problem, RQ1 to RQ4, contribution | `% RQ: RQ1, RQ2, RQ3, RQ4` |
  | `02-background.tex` | gliomas, MRI sequences, related work | `% RQ: context` |
  | `03-methods.tex` | data, split, model, strategies, protocol, statistics | `% RQ: RQ1, RQ2` |
  | `04-results-rq1.tex` | E1 and E2, the drop per pattern | `% RQ: RQ1` |
  | `05-results-rq2.tex` | E3, E4, E3b, cost test, exposure | `% RQ: RQ2` |
  | `06-error-analysis.tex` | spec 0007 outputs, labelled exploratory | `% RQ: RQ1, RQ2` |
  | `07-discussion.tex` | findings, limitations, RQ3 and RQ4 status | `% RQ: RQ1, RQ2, RQ3, RQ4` |
  | `08-conclusion.tex` | answers per RQ | `% RQ: RQ1, RQ2` |
  | `A-reproducibility.tex` | commands, commits, archive hash | `% RQ: context` |
- In chapters, results come only through `\resultinput{tables/<name>}`, `\resultinput{figures/<name>}` and `\result{<name>}` (a `\res<name>` macro from `experiments/0009-thesis-build/assets.toml`). Never type a result number. A value fixed before any result (an alpha, a margin) goes through `\protocol{<value>}` and needs a `[[protocol]]` entry in `assets.toml`. Run `check_thesis.py --final` before submission.
- `refs.bib` is shared (19 entries, all UNVERIFIED). `figures/` holds generated figures only.

## Voice and style
Short plain sentences. "We" for method, passive allowed in results. British spelling (tumour, oedema) in all documents.

## Citations
Use keys from `refs.bib` only. No citation without a note in `docs/literature/`. Entries stay unverified until the `researcher` agent checks DOI/arXiv, authors, year, and that the claim is in the paper.

## Figures and tables
Generated from `results/`. Each has a caption, a label, and a sentence in the text referring to it.

## Terminology
Regions: WT (whole tumor), TC (tumor core), ET (enhancing tumor). Modalities: T1, T1ce, T2, FLAIR. "Missing pattern" means a fixed subset of available modalities. "Baseline" means the complete-input model unless stated.

## Do not
Pad, repeat the abstract verbatim in the conclusion, claim more than the evidence shows, leave `TODO` or `[CITE?]` in a submitted chapter, promise a metric value, call a cross-release test "external validation" without shown independence.
