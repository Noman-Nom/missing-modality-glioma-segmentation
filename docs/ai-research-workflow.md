# How we do research with AI agents

A working guide to the method behind this repository. It shows how one researcher and a set of AI agents plan, build, check and record a machine learning study so that every number can be trusted and reproduced.

It is written for researchers who want to copy the method into their own project (for example a remote sensing study). Every example comes from this repo, a master's thesis on brain tumour segmentation with missing MRI sequences. Counts are as of 2026-11-21.

---

## 1. The idea in one paragraph

The AI does the typing, the searching and the first round of checking. The human owns every decision that matters: the research questions, the methods, the statistics, when the test data is opened, and what goes in the thesis. The AI never runs long jobs. It runs fast checks, prints the slow commands, and the human runs them and pastes back the result. Everything the AI learns or decides is written to files in the repo, not left in a chat, so the next session (or another tool, or a reviewer) starts from the same facts.

Three habits carry most of the weight:

1. **Write it down before you build it.** A decision becomes an ADR (architecture decision record). A feature becomes a spec with numbered acceptance criteria.
2. **Prove it with code, not with words.** Every acceptance criterion has a check in `verify.md`, and most have a test.
3. **Seal the protocol before you see results.** Our analysis plan was frozen in a git tag (`prereg-v1`) before the test fold was opened.

---

## 2. Who does what

| Role | Who | What they do | What they never do |
|---|---|---|---|
| Researcher | Human | Chooses questions and methods, approves specs, runs GPU and long jobs, reads results, pushes to GitHub, opens pull requests | Let the AI choose a statistical test or open the test fold |
| Main agent | Claude Code (one chat per milestone) | Runs the skills below, writes code, specs, tests and records, runs fast gates | Poll a long training job, invent a citation, round up a result, push |
| Workflow skills | Nine skills in `.claude/skills/` | Give each stage a fixed procedure and a fixed output location | Get hand edited (they are vendored, see §9) |
| `scout` subagent | Small, cheap model, read only | Scans many files and returns a short map (paths, patterns, gotchas) | Edit anything |
| `researcher` subagent | Read only, web access | Looks up sources and verifies citations (DOI, authors, year, venue, the exact claim) | Write to the repo |
| Fresh reviewer | A different model in a new session | Reviews a branch before merge with no memory of writing it | Edit code |

The fresh reviewer matters. A model that wrote the code tends to approve its own reasoning. In this repo the reviews in `docs/reviews/` name the reviewing model and note that the author was in a different session.

---

## 3. The repository layout

```
AGENTS.md                  Root rules for every AI tool (the single source of truth)
CLAUDE.md                  Two lines: "see AGENTS.md" plus an import
.claude/
  skills/                  Nine workflow skills + four tool skills (vendored)
  agents/                  scout.md, researcher.md
  README.md                Where the skills came from, how to update them
context/
  project-overview.md      Problem, research questions (RQ1 to RQ4), setup answers
  progress-tracker.md      Done / in progress / next, with dates and run ids
  project-draft.md         The original idea, kept for reference
docs/
  scope/thesis/scope.md    The living feature list with status per feature
  architecture/decisions/  ADRs: 0001 environment, 0002 GPU platform, 0003 paper search
  specs/thesis/NNNN-name/  index.md (build spec), verify.md (checks), rationale.md (why)
  reviews/                 One file per fresh model review
  literature/              index.md (verified or not), review-notes.md, search logs
  whats-built.md           What exists right now, in plain words
data/
  DATA.md                  Every dataset: source, licence, hash, who may access it
  raw/  processed/  splits/   raw is read only; splits are made by code
experiments/
  AGENTS.md                Experiment code rules (nested AGENTS.md)
  common/                  The only shared code (data, model, metrics, stats, seed, runlog...)
  0000-data-audit/ ... 0007-confirmation/   One folder per experiment
results/                   Outputs only; never edited by hand
tests/                     Fast tests (AI runs) and slow tests marked `slow` (human runs)
writing/
  AGENTS.md                Writing rules (LaTeX, British spelling, citation rule)
  refs.bib                 Bibliography
  proposal/  tracer/  figures/  tables/
.githooks/pre-commit       Blocks secrets, MRI data and large files
.github/workflows/ci.yml   Builds the writing, runs lint and tests
```

Numbers today: 83 commits, 6 specs, 3 ADRs, 6 fresh model reviews, 8 experiment folders, about 25 test files.

### Why each piece exists

- **`AGENTS.md` at the root and in subfolders.** AI tools read these first. The root file holds rules for the whole project. `experiments/AGENTS.md` and `writing/AGENTS.md` add rules for their own area. They are tool agnostic, so any assistant can use them. `CLAUDE.md` only points to `AGENTS.md`, so there is one copy of each rule.
- **`context/`.** The short memory of the project. `progress-tracker.md` is updated in the same commit as the work, so it never drifts.
- **`docs/specs/`.** Each feature has three files. `index.md` says exactly what to build. `verify.md` says how each criterion is proven. `rationale.md` records the options considered and why one won.
- **`docs/reviews/`.** The fresh reviewer's report, kept forever. It shows an examiner that the code was checked by someone other than its author.
- **`experiments/common/`.** Experiments never import from each other, only from `common/`. That keeps every strategy scored by exactly the same code.

---

## 4. The rules every agent follows

These live in `AGENTS.md`. They are the part of the method that most protects the science.

**Research integrity**
- Every number, table and figure in the thesis comes from a script in `experiments/` with a fixed seed and a logged config. No manual copying of results.
- Never fabricate or round up a result. If a run did not happen or failed, say so.
- Never invent a citation. A source may be cited only if a note exists in `docs/literature/` and the entry is in `refs.bib`. If unsure, write `[CITE?]`.
- The evaluation protocol is fixed before test results are seen. Thresholds and model selection use validation data only.
- Fair comparison: same subjects, splits, metrics and seeds. Claim a benefit only if a paired test supports it.
- No data leakage. Splits are made by code at subject level and checked by a test.

**Data**
- Raw data is read only. Cleaning and splitting are code.
- No medical images or masks in git (the pre-commit hook enforces this).
- Labels and channel order are mapped per dataset, from the dataset's own documentation, and checked by a test.
- Two datasets that may share cases are never called "external validation" unless independence is shown.

**Change control**
- No new framework, dataset, platform or paid service without an ADR first. The AI proposes, it does not install.
- A new experiment is a new folder.
- Every experiment ships a check: shapes, determinism with the same seed, no leakage, and a metric on a toy case with a known answer.

**How the AI works**
- Never poll a long command. Run fast gates only. For anything slow, print the command and ask the human to paste the last two lines.
- Read narrowly (`grep`, `sed -n`, `tail`). Never dump a long log.
- One milestone per chat. Finish, report, stop.
- Announce every file before creating it.
- When a fact, number or source is uncertain, say so and ask.

---

## 5. The workflow, stage by stage

Each stage is a skill you call with a slash command. Each one has a single job and writes to a known place.

```
/audit ──> /scope ──> /architect ──> /develop ──> /check verify ──> /test
                          ^              |                              |
                          |   decision   |                              v
                          └── owed ──────┘           (claim features) /check review ──> /document ──> /sync
                                                                        
                     /debug  ← whenever a check or test fails for an unclear reason
```

### Two tiers of rigour

Our scope file sets the workflow per feature:

- **Every feature:** `/develop`, then `/check verify`, then `/test`.
- **Features that become thesis claims** (marked `· GA` in `scope.md`): also a fresh model `/check review` and `/document`.

So infrastructure moves fast, and anything an examiner will read gets the full treatment.

### `/audit`: set up the AI context

**When:** at the very start, or when an area has no docs.
**Writes:** `AGENTS.md` files and thin `CLAUDE.md` pointers. It adds only what is missing and never overwrites what you wrote.
**Here:** it produced the root `AGENTS.md`, `experiments/AGENTS.md` and `writing/AGENTS.md`.

### `/scope`: decide what to build, in what order

**When:** planning the project, planning the next slice, or after shipping to reconcile.
**Writes:** `docs/scope/<area>/scope.md`, a coarse feature list with a status per feature.
**Here:** we chose a *tracer bullet* approach: one thin thread through data, model, evaluation and writing, working end to end, then thickened. The first slice trained a tiny model and produced a real LaTeX table before any serious training.

### `/architect`: make the load bearing decisions

**When:** a method, metric, split, statistic or tool must be chosen, or `/develop` says a decision is owed.
**Does:** asks you detailed questions, recommends an answer, and writes the spec.
**Writes:** `docs/specs/<area>/NNNN-name/` (`index.md`, `verify.md`, `rationale.md`) and, for tooling, an ADR.
**Here:** spec 0004 (missing modality evaluation) has 20 numbered acceptance criteria. It doubles as the written analysis protocol, so the statistics cannot change after the numbers are seen. Spec 0006 was cross checked by a second model before it was accepted.

A good acceptance criterion is testable and leaves no room for judgement. A real example, shortened:

> **AC-7 Test gate.** `--fold test` stops with exit 2 unless all hold: `--open-test` is given, `--quick` is not, the git tree is clean, a finished validation evaluation exists and passes its checks, and the protocol hash, config hash, checkpoint hash and split file hash all equal the validation run's.

This turns "we promise not to peek at the test set" into code that refuses to run.

### `/develop`: build from the spec

**When:** a spec is approved.
**Does:** reads the spec and the `AGENTS.md` files, builds, and moves the feature forward in the scope. If something load bearing is undecided and no spec records it, it stops and sends you back to `/architect`.
**Uses:** the `scout` subagent to map existing code cheaply before changing it.
**Here:** a branch per milestone (`feat/`, `exp/`, `write/`, `fix/`, `docs/`), one Conventional Commit per milestone.

### `/check verify`: prove the spec is met

**When:** after `/develop`.
**Does:** goes through every acceptance criterion and proves it, using `verify.md`.
**Writes:** a report under `docs/reviews/`. It never edits code.
**Here:** `verify.md` splits the checks into *fast* (the AI may run them: `uv run pytest -q`, `uv run ruff check .`) and *slow* (the human runs them on the GPU and pastes the last two lines). A verify can end **BLOCKED**: no failures, but some checks wait on human runs. That is an honest result, not a pass.

### `/test`: write the test suite

**When:** after code is built or changed.
**Does:** targets the uncommitted changes and picks a strategy per file: happy path, edge cases, error states. It reads `test-preferences.json` for the framework.
**Here:** fast tests in `tests/`, slow and GPU tests marked `slow`. The suite grew to 941 passing tests by the time the protocol was sealed.

### `/check review`: a fresh model reviews the branch

**When:** before a pull request, for claim features.
**Does:** a senior code review by a model that did not write the code.
**Writes:** `docs/reviews/<date>-<branch>.md` with a verdict and findings by severity.
**Here:** the review of the E3/E4 strategy branch approved it, with points on rigour. One finding: the multiple testing correction (Holm) covered 3 comparisons per region while 9 claims were printed. The reviewer noted this was fixed in the spec before any test number, so it was a design choice to state in the thesis, and must **not** be changed after the test opens. This is the kind of point an examiner raises, and it was caught months early.

### `/document`: write the human facing prose

**When:** after a claim feature is verified and reviewed.
**Writes:** a PR description, changelog entry, release note or postmortem, drafted from the real commits and diff.

### `/sync`: keep the knowledge current

**When:** the last step around merge.
**Does:** small, targeted edits to the `AGENTS.md` files, reconciles the scope from evidence in the repo, and flags specs the change made stale. It never rewrites whole sections or prose you wrote.

### `/debug`: find the root cause

**When:** a test fails for an unclear reason, a verify finds a failure, or behaviour is wrong.
**Does:** reproduce, localise, form a hypothesis, test it, make the minimal fix, verify. Hands a regression test to `/test`. No new features, no extra refactors.

---

## 6. How research integrity is built into the code

This is what turns a careful process into one an examiner can check.

| Safeguard | How it works here |
|---|---|
| Fixed splits | `experiments/0001-splits/` makes a subject level split once. A test checks no subject sits in two folds. A reproduce check rebuilds it to a temp file and compares; the committed split is never regenerated. |
| Run record | Every run writes `run.json`: config hash, git commit, seed, library versions, GPU, timings, status. |
| Determinism check | Two quick runs with the same seed give byte identical outputs on CPU. |
| Toy cases with known answers | Every metric and statistic (Dice, HD95, Wilcoxon, Holm, Friedman, bootstrap) is tested on a case where the right answer is known in advance. |
| Sealed protocol | A `protocol_hash` covers the source code that loads, labels and predicts. If any of it changes after the validation run, the test gate closes. |
| Test gate | Code refuses to score the test fold unless every condition holds (AC-7 above). Each real opening is also logged by hand in the progress tracker, because a gate can be bypassed by deleting a folder. |
| Preregistration | The analysis plan, hypotheses and decision rules were frozen in a git tag (`prereg-v1`) with a GitHub Release, before any test result existed. |
| Verdict without judgement | `analyse.py` prints the hypothesis result from a fixed template under the pre-stated decision rule. No human wording of results. |
| Paired, corrected statistics | All strategies are scored on the same subjects; differences use paired tests with a multiple testing correction fixed in the spec. |
| Resume safety | A long sweep can resume after a crash, and refuses to resume on a different commit, config, device or GPU, so one results file never mixes two machines. |

### Division of labour on compute

Training runs on a cloud GPU (recorded in ADR 0002), because the local laptop has only 4 GB of VRAM. Each experiment has a runbook (`KAGGLE.md`) that pins the exact git commit to clone, so a resumed session matches the run record. The AI writes the runbook and the checks. The human starts the session, waits, copies results into `results/`, and runs the check script.

---

## 7. Literature and citations

The AI must never invent a citation. In practice:

1. Searches are logged in `docs/literature/search-log.csv`, candidates in `candidates.csv` (a fetch script and ADR 0003 cover how papers are found and downloaded).
2. Each paper read gets notes in `docs/literature/review-notes.md`.
3. `docs/literature/index.md` lists every bibliography key with a **Verified** column.
4. The `researcher` subagent verifies DOI or arXiv id, authors, year, venue, and the specific claim used.
5. Until then the entry is marked unverified, and text that needs a source carries `[CITE?]`.

**The honest lesson.** Early on, 19 entries in `refs.bib` were written from the AI's memory. The index says so in bold, and none of them is treated as verified. AI memory is a good place to *start* a search, never a source. Write this rule into your project on day one.

A gate links literature to the science: spec 0006 requires at least 50 papers read before the single test opening, so the final claim is framed against the field, not just our own runs.

---

## 8. Records that keep sessions in step

Each chat starts cold, so state lives in files:

- **`context/progress-tracker.md`**: dated lines saying what was done, the run ids, what was *not* done ("test fold not opened, no test number exists"), and what is next.
- **`docs/whats-built.md`**: what exists now, in plain words.
- **`docs/reviews/`**: every verify and review report.
- **ADRs and specs**: why each choice was made.
- **Git history**: one Conventional Commit per milestone (`feat(...)`, `docs(confirmation): record run 4 of 9`).

Git rules: the AI commits with explicit paths (`git add <file>`, never `git add .`, because parallel chats share one checkout). The human pushes and opens pull requests; the AI prints the commands and a paste ready PR summary. Small docs only changes go straight on `main` with no PR.

---

## 9. Where the skills came from

The nine workflow skills are vendored from `jsmastery-pro/skills` under the MIT licence (version and commit as recorded in `.claude/README.md`; the licence is in `.claude/SKILLS-LICENSE`). They were written for software products, and work well for research because a spec with acceptance criteria is very close to a preregistered protocol.

We never edit the skills. Every project specific rule goes in `AGENTS.md`. That keeps the skills updatable: clone upstream, `diff -r` against `.claude/skills/`, review, copy.

Tool skills (installed with `npx skills add`, tracked in `skills-lock.json`): `pytorch-patterns`, `python-testing-patterns`, `modern-python`, `scipy-best-practices`.

---

## 10. What worked, and what to watch

**Worked well**
- Specs with numbered criteria. Vague requests produce vague code; "AC-3: exactly n × 15 × 3 rows, any NaN sets status failed" does not.
- A fresh reviewer model. It found rigour issues the authoring session had argued itself past.
- Recording what did **not** happen. "No test number exists" in the tracker stops anyone, human or AI, from assuming otherwise.
- The tracer bullet. A full thin pipeline early exposed problems with data, caching and LaTeX output long before the expensive runs.

**Watch for**
- **AI memory presented as fact**: citations, dataset label IDs, channel order, licence terms. Each must come from a primary source and be recorded.
- **Specs growing too large.** Spec 0004 has 20 criteria. That is fine for a protocol, but split features when you can.
- **Long chats.** One milestone per chat keeps context clean. Start a new chat and let it read the tracker.
- **Peeking.** Keep scores out of chats when you are checking that runs finished. Read status and row counts, not metrics, until the protocol says you may.

---

## 11. Adapting the method to remote sensing

The method carries over unchanged. The domain rules in `AGENTS.md` change. These are recommendations to think through with `/architect`, each becoming an ADR or a spec. Sources for the claims below still need to be found and verified (`[CITE?]`).

| Thesis rule | Remote sensing version to consider |
|---|---|
| Subject level split | **Spatial (and, where relevant, temporal) split.** Neighbouring pixels and tiles are correlated, so random pixel or patch splits can leak [CITE?]. Split by region, block or scene, and test that no block appears in two folds. |
| Channel order per dataset | **Band order and meaning per sensor and product level.** Record band names, wavelengths, resolution and scaling from the product documentation, and test the mapping. |
| Labels per dataset | Class maps per dataset, including no data and cloud values. |
| Raw data read only | Same. Add the coordinate reference system (CRS), tiling and resampling as code, never by hand in a GIS tool. |
| Data terms in `DATA.md` | Check the licence of every imagery and label source, and record it in `DATA.md`. Do not rely on memory for licence terms; commercial imagery often has stricter terms than open missions. |
| No MRI in git | No imagery or large rasters in git. Update the pre-commit hook for `.tif`, `.jp2`, `.nc` and similar. |
| Missing modalities | Natural analogues: cloud cover, missing bands, missing dates, or a missing sensor (for example optical without radar). The same "patterns defined in advance" rule applies. |
| External validation | Only call a region or dataset external if independence (location, time, labelling) is shown in `DATA.md`. |
| Hardware ADR | Record GPU, memory and storage limits; large scenes often need tiling and caching decisions early. |

### Starting a new project with this method

1. Create the repo. Copy `.claude/` (skills, agents, licence) and the folder skeleton from §3.
2. Run `/audit` to write the first `AGENTS.md`. Edit it by hand to add your domain rules (§11).
3. Write `context/project-overview.md`: the problem, research questions, and constraints.
4. Run `/scope` and pick a build approach. A tracer bullet is a good default.
5. Write ADR 0001 for the environment (language, package manager, lock file).
6. Run `/architect` for the first feature: data audit and the split.
7. Loop: `/develop`, `/check verify`, `/test`, and for claim features `/check review` and `/document`, then `/sync`.
8. Before the first real evaluation: seal the protocol in a tag.
