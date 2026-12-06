"""Eval folders -> the three seed comparison of the chosen arm X against E1 and E3 (spec 0009).

    uv run python experiments/0010-complete-cost/compare_v2.py --runs \
        experiments/0010-complete-cost/runs.toml --fold val
    uv run python experiments/0010-complete-cost/compare_v2.py --runs \
        experiments/0010-complete-cost/runs.toml --fold test
X is `chosen` in the committed experiments/0010-complete-cost/selection.json (the copy select.py
wrote, AC-8). The active arms are X, plus E3x when X is E9 (AC-9); E1 and E3 are always the
comparators, read as they are from results/0007-confirmation/evals/. New arm evals are read from
--evals (results/0010-complete-cost/evals/). Exit 2, printing every failed rule and writing
nothing, unless every AC-14 guard holds. For each subject, region and pattern, an arm's value is
the mean over its 3 seeds, so n is the number of subjects (AC-15). Writes <out>/compare-<fold>/
with summary.csv, patterns.csv, per_seed.csv, verdict.txt (H5, H6, H7 per region, and H8 when X is
E9) and run.json, last (AC-19). All numbers come from metrics.csv of the evals, so it uses no GPU.
A finished folder is refused unless --rerun-reason is given.

--fold val needs a committed tree, with no untracked file, and no new arm test eval on disk.
--fold test needs the val record with the same compare_hash_v2 and run ids, and every new arm test
eval made at the commit in compare-val/preflight-v2.json, which descends from prereg-v2.

--fold test --preflight runs every guard of AC-14 and AC-23 that needs no test metric (AC-24): the
manifest and run checks, the val evals of every slot, the pinned protocol_hash, the open_test.py
gate for each new arm run (its Kaggle site rules excepted), the val record, and that the val
compare commit is an ancestor of HEAD (a squash merge would only show on Kaggle). It reads no test
case. Only on a pass it writes compare-val/preflight-v2.json (status, git_commit, date). It first
deletes an older record, unless a new arm *-test eval exists: then the record stays as it is.

per_seed.csv holds each seed alone, then rows with seed "43+44": the arms averaged over seeds 43
and 44 only, because seed 42 picked X (AC-9). Descriptive, no p value. The router rows of
summary.csv take E1 at pattern 1 and E3 at patterns 2 to 15 (AC-18).

cost_label, seeds_agree, seeds_within, seeds_above, seed_word, averaged and paired are copied from
the sealed 0007-confirmation/compare_seeds.py, never imported (AC-15, AC-29); a test proves both
give the same numbers and labels for E3 minus E1.
"""
import argparse
import csv
import json
import shutil
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE))
import check_complete_cost as ccc
import open_test as ot
from common.cache import sha256_file
from common.data import REGIONS
from common.evaluation import check_rules, descends_from_tag, is_ancestor, protocol_hash
from common.missing import PATTERNS
from common.runlog import git_info, load_config, load_run
from common.stats import bootstrap_ci, bootstrap_indices, holm, paired_wilcoxon
from open_test import PREREG_V2, compare_hash_v2

REPO = Path(__file__).resolve().parents[2]
# protocol_hash() at prereg-v1, copied from 0007-confirmation/compare_seeds.py; a test keeps them
# equal, and equal to protocol_hash() today (AC-29)
EXPECTED_PROTOCOL_HASH = "48925eb52e0cbc05ee97ec1715484ad3cff7fc9573d8f3a68d6bf64abfe6745c"
EQUIV_MARGIN = 0.015  # in Dice, the margin of spec 0006, AC-14
SEEDS = (42, 43, 44)
LATE_SEEDS = (43, 44)  # the seeds that did not pick X (AC-9)
LATE = "43+44"
COMPARATORS = ("e1", "e3")
NEW_ARMS = ("e8", "e9", "e3x")
CONTROL = {"e9": "e3x"}  # the arm that goes on beside X (AC-9)
SELECTION = HERE / "selection.json"
COMPARATOR_EVALS = Path("results") / "0007-confirmation" / "evals"
PREFLIGHT_V2 = "preflight-v2.json"
METRICS = ("dice", "hd95_mm")
PRIMARY = "incomplete"
COMPLETE = "complete"
ROUTER = "router"
SCORES = {COMPLETE: [p.id for p in PATTERNS.values() if not p.missing],
          PRIMARY: [p.id for p in PATTERNS.values() if p.missing]}
SAME_EVAL_KEYS = ("fold", "n_cases", "protocol_hash", "config_hash", "splits_sha256", "gpu")
SUMMARY_COLUMNS = ["family", "arm", "metric", "region", "level", "comparison", "n", "mean_first",
                   "mean_second", "mean_diff", "median_diff", "ci_low", "ci_high", "ci_level",
                   "n_nonzero", "wilcoxon_stat", "p_raw", "p_holm"]
PATTERN_COLUMNS = ["metric", "region", "pattern_id", "pattern_name", "comparison", "n",
                   "mean_first", "mean_second", "median_first", "median_second", "mean_diff",
                   "median_diff", "ci_low", "ci_high", "n_nonzero", "wilcoxon_stat", "p_raw",
                   "p_holm"]
PER_SEED_COLUMNS = ["seed", "metric", "region", "level", "comparison", "mean_diff", "median_diff"]
RUN_JSON_KEYS = ("compare_id", "status", "fold", "n_cases", "arm", "run_ids", "eval_commits",
                 "eval_sha256", "seeds", "alpha", "equiv_margin", "compare_hash_v2",
                 "protocol_hash", "splits_sha256", "prereg_tag", "git_commit", "git_dirty",
                 "rerun_reason", "superseded")
P_COLUMNS = {"p_raw", "p_holm"}


def label(arm, seed):
    return f"{arm} seed{seed}"


def slot_key(slot):
    return f"{slot[0]}_seed{slot[1]}"


def active_arms(x):
    """The new arms that get 3 seeds: X, and E3x beside E9 (AC-9)."""
    return (x, CONTROL[x]) if x in CONTROL else (x,)


def contrasts(x):
    """(name, first, second) of every AC-16 contrast: d = value(first) - value(second)."""
    return (("X-E1", x, "e1"), ("X-E3", x, "e3"), *((("E9-E3x", "e9", "e3x"),) if x == "e9"
                                                     else ()))


# --- copied from 0007-confirmation/compare_seeds.py (AC-29); keep the bodies in step -------------

def averaged(frames, seeds=SEEDS):
    """{arm: metrics with one row per (case, region, pattern), the mean over the arm's seeds}
    (AC-15). The arms are those of frames; seeds defaults to all 3."""
    return {arm: pd.concat([frames[arm, s] for s in seeds])
            .groupby(["case", "region", "pattern_id"], as_index=False)[list(METRICS)].mean()
            for arm in dict.fromkeys(a for a, _ in frames)}


def paired(first, second, indices, ci=0.95):
    """The columns of one row that describe the pair of per subject arrays (first, second)."""
    d = first - second
    low, high = bootstrap_ci(d, indices, ci)
    return {"n": len(d), "mean_first": first.mean(), "mean_second": second.mean(),
            "mean_diff": d.mean(), "median_diff": float(pd.Series(d).median()),
            "ci_low": low, "ci_high": high, "ci_level": round(ci * 100),
            "n_nonzero": int((d != 0).sum())}


def cost_label(ci_low, ci_high, margin=EQUIV_MARGIN):
    """The label of spec 0006, AC-14, on unrounded bounds, with strict comparisons."""
    if -margin < ci_low and ci_high < margin:
        return "equivalent"
    if ci_high < 0:
        return "cost"
    if ci_low > 0:
        return "gain"
    return "inconclusive"


def seed_means(per_seed, region, name, level):
    """The unrounded Dice mean_diff of each seed, from the rows per_seed.csv is written from."""
    return [r["mean_diff"] for r in per_seed
            if (r["metric"], r["region"], r["level"], r["comparison"])
            == ("dice", region, level, name)]


def seeds_agree(per_seed, region, name, mean_diff):
    """How many seeds have a Dice mean_diff at pattern 1 of the same sign as the averaged one."""
    return sum(np.sign(v) == np.sign(mean_diff)
               for v in seed_means(per_seed, region, name, COMPLETE))


def seeds_within(per_seed, region, name):
    """How many seeds have a Dice mean_diff at pattern 1 strictly inside the margin."""
    return sum(-EQUIV_MARGIN < v < EQUIV_MARGIN
               for v in seed_means(per_seed, region, name, COMPLETE))


def seeds_above(per_seed, region, name, level, floor):
    """How many seeds have a Dice mean_diff strictly above floor at this level."""
    return sum(v > floor for v in seed_means(per_seed, region, name, level))


def seed_word(word, *counts):
    """Spec 0006, AC-32: a claim stands only if every count covers all the seeds. This adds a
    condition and removes none, so it runs only on a word that is a claim."""
    return "split" if any(c < len(SEEDS) for c in counts) else word

# --- end of the copies ----------------------------------------------------------------------------


def with_router(means):
    """means plus the router reference: E1 at pattern 1, E3 at patterns 2 to 15 (AC-18)."""
    e1, e3 = means["e1"], means["e3"]
    router = pd.concat([e1[e1["pattern_id"].isin(SCORES[COMPLETE])],
                        e3[e3["pattern_id"].isin(SCORES[PRIMARY])]])
    return means | {ROUTER: router.sort_values(["case", "region", "pattern_id"],
                                               ignore_index=True)}


def wide_tables(means, metric, region):
    """{arm: one row per case (sorted, so all rows pair up), one column per pattern}."""
    return {arm: df[df["region"] == region].pivot(index="case", columns="pattern_id",
                                                  values=metric)
            for arm, df in means.items()}


def level_score(wide, arm, level):
    """One number per subject: the mean over the level's patterns."""
    return wide[arm][SCORES[level]].mean(axis=1).to_numpy()


def scored_row(family, x, wide, region, level, comparison, indices, ci=0.95, test=True):
    """One Dice row of summary.csv. p_holm stays blank (no Holm, AC-16); test=False leaves the
    Wilcoxon columns blank too, for a descriptive row."""
    name, a, b = comparison
    first, second = level_score(wide, a, level), level_score(wide, b, level)
    row = dict.fromkeys(SUMMARY_COLUMNS) | {
        "family": family, "arm": x, "metric": "dice", "region": region, "level": level,
        "comparison": name, **paired(first, second, indices, ci)}
    if test:
        row["wilcoxon_stat"], row["p_raw"] = paired_wilcoxon(first - second)
    return row


def summary_rows(means, x, indices):
    """Every summary.csv row: H5, H6, H7 and H8 per region, then the router rows."""
    by_name = {name: (name, a, b) for name, a, b in contrasts(x)}
    wides = {g: wide_tables(with_router(means), "dice", g) for g in REGIONS}
    rows = [scored_row("H5", x, wides[g], g, COMPLETE, by_name["X-E1"], indices) for g in REGIONS]
    rows += [scored_row("H6", x, wides[g], g, PRIMARY, by_name["X-E3"], indices, ci=0.90)
             for g in REGIONS]
    rows += [scored_row("H7", x, wides[g], g, COMPLETE, by_name["X-E3"], indices)
             for g in REGIONS]
    if "E9-E3x" in by_name:
        rows += [scored_row("H8", x, wides[g], g, COMPLETE, by_name["E9-E3x"], indices)
                 for g in REGIONS]
    rows += [scored_row("descriptive", x, wides[g], g, level, ("X-router", x, ROUTER), indices,
                        test=False) for g in REGIONS for level in (COMPLETE, PRIMARY)]
    return rows


def pattern_rows(means, x, metric, region, indices):
    """The patterns.csv rows of one (metric, region): X-E1 and X-E3 per pattern, with Holm over
    the 15 patterns of each comparison (AC-18). Descriptive."""
    wide = wide_tables(means, metric, region)
    lines = contrasts(x)[:2]
    tests = {name: {p: paired_wilcoxon(wide[a][p].to_numpy() - wide[b][p].to_numpy())
                    for p in PATTERNS} for name, a, b in lines}
    adjusted = {name: dict(zip(by_pattern, holm([p for _, p in by_pattern.values()]), strict=True))
                for name, by_pattern in tests.items()}
    rows = []
    for p in PATTERNS:
        for name, a, b in lines:
            first, second = wide[a][p].to_numpy(), wide[b][p].to_numpy()
            pair = paired(first, second, indices)
            del pair["ci_level"]
            rows.append(dict.fromkeys(PATTERN_COLUMNS) | pair | {
                "metric": metric, "region": region, "pattern_id": p,
                "pattern_name": PATTERNS[p].name, "comparison": name,
                "median_first": float(pd.Series(first).median()),
                "median_second": float(pd.Series(second).median()),
                "wilcoxon_stat": tests[name][p][0], "p_raw": tests[name][p][1],
                "p_holm": adjusted[name][p]})
    return rows


def seed_rows(by_arm, seed, x):
    """The per_seed.csv rows of one seed, or of LATE, from {arm: metrics}. No p value."""
    rows = []
    for metric in METRICS:
        for region in REGIONS:
            wide = wide_tables(by_arm, metric, region)
            for level in (PRIMARY, COMPLETE):
                for name, a, b in contrasts(x):
                    d = level_score(wide, a, level) - level_score(wide, b, level)
                    rows.append({"seed": seed, "metric": metric, "region": region,
                                 "level": level, "comparison": name,
                                 "mean_diff": float(d.mean()),
                                 "median_diff": float(pd.Series(d).median())})
    return rows


def per_seed_rows(frames, x):
    """Each seed on its own (AC-18). The seed checks read only these rows."""
    arms = dict.fromkeys(a for a, _ in frames)
    return [r for s in SEEDS for r in seed_rows({a: frames[a, s] for a in arms}, s, x)]


def late_rows(frames, x):
    """The arms averaged over seeds 43 and 44 only, seed LATE (AC-9). Descriptive."""
    return seed_rows(averaged(frames, LATE_SEEDS), LATE, x)


def claim_line(h, name, r, per_seed, x=None):
    """An H5 or H8 line: the 4 labels from one 95% CI, then the seed rule (AC-16)."""
    low, high = r["ci_low"], r["ci_high"]
    agree = seeds_agree(per_seed, r["region"], name, r["mean_diff"])
    within = seeds_within(per_seed, r["region"], name)
    word = cost_label(low, high)
    if word == "equivalent":
        word = seed_word(word, within)
    elif word in ("cost", "gain"):
        word = seed_word(word, agree)
    arm = f"arm={x}, " if x else ""
    median = f"median_diff={r['median_diff']:+.6f}, " if x else ""
    margin = f"min_margin={max(abs(low), abs(high)):.6f}, " if x else ""
    return (f"{h} {r['region']}: {word} ({name}, {arm}mean_diff={r['mean_diff']:+.6f}, {median}"
            f"ci=[{low:+.6f}, {high:+.6f}], {margin}"
            f"seeds_agree={agree}/{len(SEEDS)}, seeds_within={within}/{len(SEEDS)}, "
            f"p_raw={r['p_raw']:.6g})")


def verdict_lines(summary, per_seed, x):
    """H5, H6, H7 and, when X is E9, H8, per region, in the AC-19 formats. The p value is
    reported and never changes a label."""
    rows = {(r["family"], r["region"]): r for r in summary}
    lines = [claim_line("H5", "X-E1", rows["H5", g], per_seed, x) for g in REGIONS]
    for g in REGIONS:
        r = rows["H6", g]
        n = seeds_above(per_seed, g, "X-E3", PRIMARY, -EQUIV_MARGIN)
        word = seed_word("not worse", n) if r["ci_low"] > -EQUIV_MARGIN else "not shown"
        lines.append(f"H6 {g}: {word} (X-E3, arm={x}, mean_diff={r['mean_diff']:+.6f}, "
                     f"ci90_low={r['ci_low']:+.6f}, seeds_not_worse={n}/{len(SEEDS)}, "
                     f"p_raw={r['p_raw']:.6g})")
    for g in REGIONS:
        r = rows["H7", g]
        n = seeds_above(per_seed, g, "X-E3", COMPLETE, 0)
        word = seed_word("gain", n) if r["ci_low"] > 0 else "no gain"
        lines.append(f"H7 {g}: {word} (X-E3, arm={x}, mean_diff={r['mean_diff']:+.6f}, "
                     f"ci_low={r['ci_low']:+.6f}, seeds_agree={n}/{len(SEEDS)}, "
                     f"p_raw={r['p_raw']:.6g})")
    if x == "e9":
        lines += [claim_line("H8", "E9-E3x", rows["H8", g], per_seed) for g in REGIONS]
    return lines


def non_finite(rows):
    """Every number that goes out must be finite. Returns error strings."""
    return [" ".join(str(x) for x in r.values() if isinstance(x, str)) + f": {k} is {v}"
            for r in rows for k, v in r.items()
            if isinstance(v, (float, np.floating)) and not np.isfinite(v)]


def cell(column, v):
    """A float is %.6f, a p value %.6g, a missing value an empty field (spec 0004)."""
    if v is None:
        return ""
    if isinstance(v, (float, np.floating)):
        return f"{v:.6g}" if column in P_COLUMNS else f"{v:.6f}"
    return v


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        w.writeheader()
        w.writerows({k: cell(k, v) for k, v in r.items()} for r in rows)


# --- guards (AC-14) -----------------------------------------------------------------------------

def chosen_arm(path=None):
    """(X, errors) from the committed selection.json."""
    path = Path(path or SELECTION)
    if not path.is_file():
        return None, [f"{path} missing: run select.py, copy its file here and commit it"]
    try:
        chosen = json.loads(path.read_text()).get("chosen")
    except (json.JSONDecodeError, AttributeError) as e:
        return None, [f"{path} is not a selection record: {e}"]
    if chosen == "none":
        return None, ["selection.json says none: the study stops on val, nothing to compare"]
    if chosen not in NEW_ARMS:
        return None, [f"selection.json chosen is {chosen!r}, not one of {', '.join(NEW_ARMS)}"]
    return chosen, []


def manifest_problems(runs, root, x):
    """The check_complete_cost.py rules (AC-5, AC-6, AC-13), then: every slot of each active arm
    filled, and no seed 43 or 44 of an arm that did not go on (AC-9). Returns (errors,
    {(arm, seed): run folder} of the active slots)."""
    errors, dirs = ccc.manifest_problems(runs, root, ccc.CONFIRM_RUNS)
    errors += ccc.replaced_problems(runs, dirs)
    floor = ccc.best_score_min()
    for (arm, seed), d in sorted(dirs.items()):
        if arm in NEW_ARMS:
            errors += [f"{label(arm, seed)}: {e}"
                       for e in ccc.run_problems(arm, seed, d, root, floor, ccc.CONFIRM_RUNS)]
    arms = (*COMPARATORS, *active_arms(x))
    errors += [f"{label(arm, seed)}: empty, but {arm} is an active arm"
               for arm in arms for seed in SEEDS if (arm, seed) not in dirs]
    errors += [f"{label(arm, seed)}: filled, but {arm} did not go on (selection.json)"
               for (arm, seed) in dirs if arm in NEW_ARMS and arm not in arms and seed != 42]
    return errors, {s: d for s, d in dirs.items() if s[0] in arms}


def eval_dir(a, slot, run_id, fold=None):
    """Comparator evals in 0007-confirmation, new arm evals in --evals."""
    root = Path(a.root) / COMPARATOR_EVALS if slot[0] in COMPARATORS else Path(a.evals)
    return root / f"{run_id}-{fold or a.fold}"


def same_across(items, key):
    first_name, first = items[0]
    return [f"{name} eval: {key} differs from {first_name}" for name, rec in items[1:]
            if rec.get(key) != first.get(key)]


def eval_problems(eval_dirs, run_dirs, fold):
    """Every failed AC-14 rule on the eval folders. Returns (errors, {slot: run.json},
    {slot: metrics}), the last two empty unless all could be read."""
    errors = []
    for slot, d in eval_dirs.items():
        try:
            errors += [f"{label(*slot)} eval: {e}" for e in check_rules(d, run_dirs[slot])]
        except OSError as e:
            errors.append(f"{label(*slot)} eval: cannot read {e.filename}")
    missing = [f"{label(*slot)} eval: {d / name} missing" for slot, d in eval_dirs.items()
               for name in ("run.json", "metrics.csv", "config.toml") if not (d / name).is_file()]
    if missing:
        return errors + missing, {}, {}
    recs = {slot: load_run(d) for slot, d in eval_dirs.items()}
    frames = {slot: pd.read_csv(d / "metrics.csv") for slot, d in eval_dirs.items()}
    errors += [f"{label(*slot)} eval: fold is {rec.get('fold')!r}, expected {fold!r}"
               for slot, rec in recs.items() if rec.get("fold") != fold]
    items = [(label(*slot), rec) for slot, rec in recs.items()]
    for key in SAME_EVAL_KEYS:
        errors += same_across(items, key)
    first = next(iter(frames))
    errors += [f"{label(*slot)} eval: case set differs from {label(*first)}"
               for slot, df in frames.items() if set(df["case"]) != set(frames[first]["case"])]
    errors += [f"{label(*slot)} eval: protocol_hash is not the pinned one"
               for slot, rec in recs.items() if rec.get("protocol_hash") != EXPECTED_PROTOCOL_HASH]
    for slot, df in frames.items():
        n = sum(int(np.isinf(pd.to_numeric(df[c], errors="coerce")).sum()) for c in METRICS)
        if n:
            errors.append(f"{label(*slot)} eval: {n} infinite Dice or HD95 value(s)")
    return errors, recs, frames


def opened(evals):
    """Every new arm test eval on disk, finished or not. Any one means the look has happened."""
    return sorted(Path(evals).glob("*-test"))


def val_side_problems(evals):
    """--fold val: a clean tree, and no new arm test eval yet (spec 0006, AC-10 and AC-34)."""
    dirty = git_info()[1]
    errors = [] if dirty is False else [
        f"git_dirty is {dirty!r}, must be False: commit first, an untracked file counts too"]
    return errors + [f"{d} exists: the test was opened, so the val compare stays as it is"
                     for d in opened(evals)]


def test_side_problems(out, run_recs, eval_recs):
    """--fold test: the val record matches, and every new arm test eval was made at the
    preflighted commit, which descends from prereg-v2 (AC-14)."""
    folder = Path(out) / "compare-val"
    errors = []
    if not (folder / "run.json").is_file():
        errors.append(f"{folder} missing: run compare_v2.py --fold val first")
    else:
        rec = load_run(folder)
        if rec.get("status") != "ok" or rec.get("fold") != "val" or rec.get("git_dirty") is not False:
            errors.append("val compare: not a finished clean val record")
        if rec.get("compare_hash_v2") != compare_hash_v2():
            errors.append("val compare: compare_hash_v2 differs from now, a v2 sealed file moved")
        if rec.get("run_ids") != {slot_key(s): r["run_id"] for s, r in run_recs.items()}:
            errors.append("val compare: names other runs")
    new = {s: ev for s, ev in eval_recs.items() if s[0] in NEW_ARMS}
    errors += [f"{label(*s)} eval: commit {ev.get('git_commit')} does not descend from "
               f"{PREREG_V2}" for s, ev in new.items()
               if not descends_from_tag(ev.get("git_commit"), PREREG_V2, REPO)]
    path = folder / PREFLIGHT_V2
    if not path.is_file():
        return errors + [f"{path} missing: the preflight did not pass"]
    commit = json.loads(path.read_text()).get("git_commit")
    return errors + [f"{label(*s)} eval: commit {ev.get('git_commit')} is not the preflight's, "
                     f"{commit}" for s, ev in new.items() if ev.get("git_commit") != commit]


def preflight_problems(a, x, run_dirs, run_recs):
    """AC-24: every guard of the test path that needs no test metric. The val evals of all slots,
    the pinned protocol_hash, the open_test.py gate for each new arm run, the val record, and the
    val compare commit reachable from HEAD. Reads no test case."""
    commit, dirty = git_info()
    val_dirs = {slot: eval_dir(a, slot, rec.get("run_id"), "val") for slot, rec in run_recs.items()}
    errors, val_recs, _ = eval_problems(val_dirs, run_dirs, "val")
    protocol = protocol_hash()
    if protocol != EXPECTED_PROTOCOL_HASH:
        errors.append("protocol_hash() is not the pinned one")
    _, config = ot.eval_config()
    compare_val = Path(a.out) / "compare-val"
    for slot, rec in run_recs.items():
        if slot[0] in NEW_ARMS:
            errors += [f"{label(*slot)} gate: {e}" for e in ot.gate_problems(
                rec, run_dirs[slot], (commit, dirty), val_dirs[slot], protocol, config,
                root=a.root, runs=a.runs, compare_val=compare_val, out=a.evals)]
    if not (compare_val / "run.json").is_file():
        return errors + [f"{compare_val} missing: run compare_v2.py --fold val first"]
    rec = load_run(compare_val)
    if rec.get("run_ids") != {slot_key(s): r["run_id"] for s, r in run_recs.items()}:
        errors.append("val compare: names other runs")
    if rec.get("arm") != x:
        errors.append(f"val compare: arm is {rec.get('arm')!r}, selection.json says {x!r}")
    errors += [f"{label(*slot)} val eval: {k} differs from the val compare's"
               for slot, ev in val_recs.items() for k in ("protocol_hash", "splits_sha256")
               if ev.get(k) != rec.get(k)]
    if not is_ancestor(rec.get("git_commit"), commit, a.root):
        errors.append(f"val compare: commit {rec.get('git_commit')} is not an ancestor of "
                      f"{commit}: merge with a merge commit, never a squash")
    return errors


def folder_problems(folder, rerun_reason):
    """Only a finished folder may be replaced, and only with a reason (AC-19)."""
    if not folder.exists():
        return [f"--rerun-reason replaces a finished folder, and {folder} is not one"
                ] if rerun_reason else []
    if not (folder / "run.json").is_file() or load_run(folder).get("status") != "ok":
        return [f"{folder} exists but is not finished: look at it, then move it by hand"]
    return [] if rerun_reason else [f"{folder} is finished; give --rerun-reason to replace it"]


def guards(a):
    """Every failed rule of AC-14 and AC-19. Returns (errors, X, run records, eval folders, eval
    records, frames)."""
    if a.preflight and a.fold != "test":
        return ["--preflight is only for --fold test"], None, {}, {}, {}, {}
    x, errors = chosen_arm()
    if a.preflight:  # before every early return, so a bad manifest still prints it
        errors += [f"{d} exists: the test was opened already, so {PREFLIGHT_V2} stays as it is"
                   for d in opened(a.evals)]
    if a.fold == "val":
        errors += val_side_problems(a.evals)
    if x is None:
        return errors, None, {}, {}, {}, {}
    more, run_dirs = manifest_problems(a.runs, a.root, x)
    errors += more
    missing = [f"{label(*s)}: {d / 'run.json'} missing" for s, d in run_dirs.items()
               if not (d / "run.json").is_file()]
    if missing or more:
        return errors + missing, x, {}, {}, {}, {}
    order = [(arm, s) for arm in (*COMPARATORS, *active_arms(x)) for s in SEEDS]
    run_recs = {slot: load_run(run_dirs[slot]) for slot in order}
    if a.preflight:
        return errors + preflight_problems(a, x, run_dirs, run_recs), x, run_recs, {}, {}, {}
    eval_dirs = {slot: eval_dir(a, slot, rec.get("run_id")) for slot, rec in run_recs.items()}
    more, eval_recs, frames = eval_problems(eval_dirs, run_dirs, a.fold)
    errors += more
    if a.fold == "test":
        errors += test_side_problems(a.out, run_recs, eval_recs)
    errors += folder_problems(Path(a.out) / f"compare-{a.fold}", a.rerun_reason)
    return errors, x, run_recs, eval_dirs, eval_recs, frames


def run_record(a, x, run_recs, eval_dirs, eval_recs, cfg, superseded):
    """run.json of a finished compare, in the order of RUN_JSON_KEYS, written last."""
    first = next(iter(eval_recs.values()))
    commit, dirty = git_info()
    record = {
        "compare_id": f"compare-{a.fold}", "status": "ok", "fold": a.fold,
        "n_cases": first["n_cases"], "arm": x,
        "run_ids": {slot_key(s): rec["run_id"] for s, rec in run_recs.items()},
        "eval_commits": {slot_key(s): rec["git_commit"] for s, rec in eval_recs.items()},
        "eval_sha256": {slot_key(s): sha256_file(d / "metrics.csv") for s, d in eval_dirs.items()},
        "seeds": list(SEEDS), "alpha": cfg["alpha"], "equiv_margin": EQUIV_MARGIN,
        "compare_hash_v2": compare_hash_v2(), "protocol_hash": first["protocol_hash"],
        "splits_sha256": first["splits_sha256"], "prereg_tag": PREREG_V2, "git_commit": commit,
        "git_dirty": dirty, "rerun_reason": a.rerun_reason, "superseded": superseded}
    assert tuple(record) == RUN_JSON_KEYS
    return record


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--runs", required=True, type=Path)
    ap.add_argument("--fold", required=True, choices=("val", "test"))
    ap.add_argument("--evals", type=Path, default=REPO / "results/0010-complete-cost/evals",
                    help="the new arm evals; E1 and E3 evals come from 0007-confirmation")
    ap.add_argument("--out", type=Path, default=REPO / "results/0010-complete-cost")
    ap.add_argument("--root", type=Path, default=REPO, help="the folder that holds results/")
    ap.add_argument("--rerun-reason")
    ap.add_argument("--preflight", action="store_true", help="the checks before the test look")
    a = ap.parse_args(argv)
    record_path = Path(a.out) / "compare-val" / PREFLIGHT_V2
    # first, so a refusal leaves no record, unless the look has made it the only proof (AC-24)
    if a.preflight and a.fold == "test" and not opened(a.evals):
        record_path.unlink(missing_ok=True)
    errors, x, run_recs, eval_dirs, eval_recs, frames = guards(a)
    if errors:
        for e in errors:
            print(f"ERROR: {e}")
        return 2
    if a.preflight:
        record = {"status": "ok", "git_commit": git_info()[0],
                  "date": datetime.now(UTC).isoformat(timespec="seconds")}
        record_path.write_text(json.dumps(record, indent=2))
        print(f"preflight PASS: nothing read from the test fold, {PREFLIGHT_V2} written")
        return 0

    first = next(iter(eval_dirs))
    cfg = load_config(eval_dirs[first] / "config.toml")["eval"]
    n_cases = eval_recs[first]["n_cases"]
    # one index matrix per fold, with subjects sorted by case (AC-15)
    indices = bootstrap_indices(n_cases, cfg["bootstrap_resamples"], cfg["seed"])
    means = averaged(frames)
    summary = summary_rows(means, x, indices)
    patterns = [r for m in METRICS for g in REGIONS for r in pattern_rows(means, x, m, g, indices)]
    per_seed = per_seed_rows(frames, x)
    late = late_rows(frames, x)
    bad = non_finite([*summary, *patterns, *per_seed, *late])
    if bad:
        for e in bad:
            print(f"ERROR: {e}")
        return 2
    lines = verdict_lines(summary, per_seed, x)

    # built beside the final folder, so a crash leaves no half folder and keeps a finished one
    final = Path(a.out) / f"compare-{a.fold}"
    partial = Path(a.out) / f".compare-{a.fold}.partial"
    shutil.rmtree(partial, ignore_errors=True)
    partial.mkdir(parents=True)
    write_csv(partial / "summary.csv", SUMMARY_COLUMNS, summary)
    write_csv(partial / "patterns.csv", PATTERN_COLUMNS, patterns)
    write_csv(partial / "per_seed.csv", PER_SEED_COLUMNS, [*per_seed, *late])
    (partial / "verdict.txt").write_text("\n".join(lines) + "\n")
    superseded = None
    if final.exists():
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        superseded = f"{final.name}.superseded-{stamp}"
        final.rename(final.with_name(superseded))
    record = run_record(a, x, run_recs, eval_dirs, eval_recs, cfg, superseded)
    (partial / "run.json").write_text(json.dumps(record, indent=2))
    partial.rename(final)
    print("\n".join(lines))
    print(f"{n_cases} subjects, {len(SEEDS)} seeds, X = {x} -> {len(summary)} rows in {final}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
