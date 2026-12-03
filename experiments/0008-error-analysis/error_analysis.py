"""Error analysis on the locked confirmation outputs, descriptive and exploratory (spec 0007).

    uv run python experiments/0008-error-analysis/error_analysis.py --fold val
    uv run python experiments/0008-error-analysis/error_analysis.py --fold val --out <scratch dir>
    uv run python experiments/0008-error-analysis/error_analysis.py --fold test

Reads results/0007-confirmation/compare-<fold>/run.json and its 12 evals by run id (AC-1),
averages each arm over seeds 42, 43 and 44 (AC-2), and writes results/0008-error-analysis/<fold>/
(AC-15). The val run computes the cut points and writes experiments/0008-error-analysis/
cutpoints.json, or checks them against that file when it exists (AC-4). The test run never
computes cut points from test data: it runs only when cutpoints.json is committed, clean and equal to
a fresh computation from compare-val (AC-5), and then bins the test subjects with those frozen
numbers. Every refusal happens before the output folder is touched, so a refused run writes nothing.
--out writes to another folder (it must be absent or empty), skips the finished folder refusal, and
never writes cutpoints.json.

Writes size_strata.csv, the failure, empty truth, disagreement and worst subject tables with the
AC-6 count check (a broken count marks the run failed), and claim_map.csv parsed from the locked
verdict lines (AC-12). No p value and no test statistic is computed here (AC-13); every number is
exploratory.
"""
import argparse
import csv
import json
import math
import re
import shutil
import subprocess
import sys
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.cache import sha256_file
from common.data import REGIONS
from common.evaluation import protocol_hash
from common.runlog import RunRecord, git_info, load_config, load_run
from common.stats import bootstrap_ci, bootstrap_indices

REPO = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
# Paths are module constants read at call time, so a test can point them at a toy tree.
CONFIRMATION = REPO / "results" / "0007-confirmation"
RESULTS = REPO / "results" / "0008-error-analysis"
CUTPOINTS = HERE / "cutpoints.json"
EVAL_CONFIG = REPO / "experiments" / "0004-missing-eval" / "config.toml"

ARMS = ("e1", "e3", "e4", "e3b")
ARM_NAMES = {"e1": "E1", "e3": "E3", "e4": "E4", "e3b": "E3b"}
SEEDS = (42, 43, 44)
RUN_IDS = tuple(f"{arm}_seed{seed}" for arm in ARMS for seed in SEEDS)
PATTERN_IDS = tuple(range(1, 16))
COMPLETE_PATTERN = 1
INCOMPLETE_PATTERNS = tuple(range(2, 16))
LEVELS = ("complete", "incomplete")
BINS = ("small", "medium", "large")
# (name, first, second): the per subject diff is first minus second (AC-7)
COMPARISONS = (("E3-E1", "e3", "e1"), ("E4-E1", "e4", "e1"), ("E4-E3", "e4", "e3"),
               ("E3b-E3", "e3b", "e3"))
KEY = ["subject", "region", "pattern_id"]
METRICS = ("dice", "hd95_mm")
TRUE_ML_TOL = 1e-6  # AC-2, across evals
CUT_KEYS = ("size_t1_ml", "size_t2_ml", "hd95_p90_mm")
FOLDS = ("val", "test")
FAIL_DICE = 0.5  # AC-8: a seed averaged Dice strictly below this is a failure
WORST_N = 10  # AC-11
CASE_COLUMNS = ["arm", "region", "pattern_id", "pattern_name"]
FAILURE_COLUMNS = CASE_COLUMNS + ["n", "n_fail", "n_fail_any_seed", "rate"]
EMPTY_COLUMNS = CASE_COLUMNS + ["n_empty", "n_all_seeds_empty", "n_any_false_positive", "mean_dice"]
DISAGREE_COLUMNS = CASE_COLUMNS + ["n", "n_flag", "rate"]
WORST_COLUMNS = ["arm", "region", "rank", "subject", "dice", "hd95_mm", "true_ml", "size_bin"]
WORST_SUMMARY_COLUMNS = ["arm", "region", "bin", "count"]
SIZE_COLUMNS = ["kind", "name", "region", "level", "bin", "n", "mean_dice", "median_dice",
                "mean_diff", "median_diff", "ci_low", "ci_high"]
CLAIM_COLUMNS = ["line", "rq", "comparison", "test", "n", "verdict"]
CLAIM_LINE = re.compile(r"^(H\d[abc]?) (WT|TC|ET): (.+?) \((.*)\)$")  # AC-12, verbatim
H1_SEEDS = " All 3 E1 seeds must agree (spec 0006 AC-30)."
# The test column, fixed text per family (spec 0007, Claim map rules)
CLAIM_TEST = {
    "H1a": ("Wilcoxon signed rank per pattern 2 to 15 against pattern 1, Holm over 14, Dice; "
            "all 14 must fall (spec 0004)." + H1_SEEDS),
    "H1b": ("Friedman over the 4 single missing patterns, Holm over 3 groups, Dice (spec 0004)."
            + H1_SEEDS),
    **dict.fromkeys(("H2a", "H2b", "H2c"), (
        "Wilcoxon signed rank on the seed averaged incomplete mean, Holm over 9, all 3 seeds must "
        "agree (specs 0005 and 0006 AC-13, AC-32).")),
    **dict.fromkeys(("H3a", "H3b"), (
        "95% bootstrap CI of the mean Dice diff at pattern 1 against a margin of 0.015 "
        "(spec 0006 AC-14).")),
    "H4": ("Gain at complete input and a 90% CI bound above minus 0.015 at incomplete, "
           "intersection union, no Holm (spec 0006 AC-15)."),
}
H1_COMPARISON = {"H1a": "E1, patterns 2 to 15 vs 1", "H1b": "E1, the 4 single missing patterns"}
RUN_JSON_KEYS = ("fold", "status", "exploratory", "compare_id", "compare_hash", "run_ids",
                 "eval_sha256", "cutpoints_sha256", "git_commit", "git_dirty", "rerun_reason",
                 "protocol_hash")


class GuardError(Exception):
    """A refusal: the run exits 1 and writes nothing."""


# ---------- inputs (AC-1) ----------

def compare_record(fold):
    path = CONFIRMATION / f"compare-{fold}" / "run.json"
    if not path.is_file():
        raise GuardError(f"{path} missing")
    rec = load_run(path.parent)
    if rec.get("status") != "ok":
        raise GuardError(f"compare-{fold} status is {rec.get('status')!r}, expected 'ok'")
    for key in ("run_ids", "eval_sha256", "n_cases", "compare_hash"):
        if key not in rec:
            raise GuardError(f"compare-{fold}/run.json has no {key}")
    missing = [k for k in RUN_IDS if k not in rec["run_ids"] or k not in rec["eval_sha256"]]
    if missing:
        raise GuardError(f"compare-{fold}/run.json lacks run ids {missing}")
    return rec


def eval_problems(key, df, n_cases):
    """Every failed AC-1 shape rule on one metrics frame. Together, the row total, the subject
    count, no repeated key, regions within WT, TC, ET and patterns exactly 1 to 15 prove a full grid:
    each subject has at most 3 x 15 distinct keys, so n x 45 rows give every subject all 45."""
    errors = []
    if df["subject"].nunique() != n_cases:
        errors.append(f"{df['subject'].nunique()} subjects, expected {n_cases}")
    if len(df) != n_cases * len(PATTERN_IDS) * len(REGIONS):
        errors.append(f"{len(df)} rows, expected {n_cases} x 15 x 3")
    if set(df["pattern_id"]) != set(PATTERN_IDS):
        errors.append(f"pattern ids {sorted(set(df['pattern_id']))} do not cover 1 to 15")
    if not set(df["region"]) <= set(REGIONS):
        errors.append(f"regions {sorted(set(df['region']) - set(REGIONS))} are not WT, TC, ET")
    if df.duplicated(KEY).any():
        errors.append(f"{int(df.duplicated(KEY).sum())} repeated (subject, region, pattern)")
    for m in (*METRICS, "true_ml"):
        n = int(df[m].isna().sum())
        if n:
            errors.append(f"{n} NaN {m}")
    for flag in ("gt_empty", "pred_empty"):
        if df[flag].dtype != bool:
            errors.append(f"{flag} is not True or False on every row")
    return [f"{key}: {e}" for e in errors]


def load_inputs(fold):
    """(compare run.json, {run key: metrics frame}). Raises GuardError on any AC-1 failure."""
    rec = compare_record(fold)
    frames, errors = {}, []
    for key in RUN_IDS:
        d = CONFIRMATION / "evals" / f"{rec['run_ids'][key]}-{fold}"
        path = d / "metrics.csv"
        if not path.is_file() or not (d / "run.json").is_file():
            errors.append(f"{key}: {d} lacks metrics.csv or run.json")
            continue
        if sha256_file(path) != rec["eval_sha256"][key]:
            errors.append(f"{key}: metrics.csv sha256 differs from eval_sha256")
        status = load_run(d).get("status")
        if status != "ok":
            errors.append(f"{key}: eval status is {status!r}, expected 'ok'")
        df = pd.read_csv(path, dtype={"subject": str, "case": str})
        errors += eval_problems(key, df, rec["n_cases"])
        frames[key] = df
    if not errors:
        first = set(frames[RUN_IDS[0]]["subject"])
        errors += [f"{k}: subject set differs from {RUN_IDS[0]}" for k, df in frames.items()
                   if set(df["subject"]) != first]
    if errors:
        raise GuardError("inputs refused:\n  " + "\n  ".join(errors))
    return rec, frames


# ---------- seed averaging (AC-2) and levels (AC-3) ----------

def case_facts(frames):
    """One row per (subject, region): true_ml and gt_empty, after the AC-2 consistency checks."""
    errors, facts = [], {}
    for key, df in frames.items():
        g = df.groupby(["subject", "region"])
        if (g["gt_empty"].nunique() > 1).any() or (g["true_ml"].nunique() > 1).any():
            errors.append(f"{key}: true_ml or gt_empty differs across the patterns of a case")
            continue
        f = g[["true_ml", "gt_empty"]].first().sort_index()
        if (f["gt_empty"] & (f["true_ml"] != 0)).any():
            errors.append(f"{key}: empty truth with true_ml above 0")
        if (~f["gt_empty"] & (f["true_ml"] <= 0)).any():
            errors.append(f"{key}: a tumour with true_ml of 0 or less")
        facts[key] = f
    if not errors:
        ref = facts[RUN_IDS[0]]
        for key, f in facts.items():
            if not f.index.equals(ref.index) or not f["gt_empty"].equals(ref["gt_empty"]):
                errors.append(f"{key}: gt_empty differs from {RUN_IDS[0]}")
            elif (np.abs(f["true_ml"].to_numpy() - ref["true_ml"].to_numpy()) > TRUE_ML_TOL).any():
                errors.append(f"{key}: true_ml differs from {RUN_IDS[0]} by more than 1e-6")
    if errors:
        raise GuardError("case facts refused:\n  " + "\n  ".join(errors))
    return facts[RUN_IDS[0]].reset_index()


def seed_average(frames):
    """{arm: one row per (subject, region, pattern)}: dice and hd95_mm the mean over 3 seeds (AC-2),
    plus dice_min, the lowest seed Dice (AC-8), and all_seeds_empty, true when every seed predicted
    an empty region (AC-9). Both come from the raw per seed values, never from the mean."""
    return {arm: pd.concat([frames[f"{arm}_seed{s}"] for s in SEEDS])
            .groupby(KEY, as_index=False)
            .agg(dice=("dice", "mean"), hd95_mm=("hd95_mm", "mean"), dice_min=("dice", "min"),
                 all_seeds_empty=("pred_empty", "all"))
            for arm in ARMS}


def pattern_names(frames):
    """{pattern_id: pattern_name} from metrics.csv. Refused if an id has two names."""
    pairs = pd.concat([df[["pattern_id", "pattern_name"]] for df in frames.values()])
    pairs = pairs.drop_duplicates()
    if pairs["pattern_id"].duplicated().any():
        raise GuardError("a pattern_id has more than one pattern_name across the evals")
    return dict(zip(pairs["pattern_id"].astype(int), pairs["pattern_name"]))


def with_facts(means, facts):
    """{arm: the seed averaged rows joined to their case facts (true_ml, gt_empty)}."""
    return {arm: df.merge(facts, on=["subject", "region"], how="left", validate="many_to_one")
            for arm, df in means.items()}


def level_values(means, metric="dice"):
    """{arm: frame indexed by (subject, region), columns complete and incomplete} (AC-3)."""
    out = {}
    for arm, df in means.items():
        wide = df.pivot_table(index=["subject", "region"], columns="pattern_id", values=metric)
        out[arm] = pd.DataFrame({"complete": wide[COMPLETE_PATTERN],
                                 "incomplete": wide[list(INCOMPLETE_PATTERNS)].mean(axis=1)})
    return out


# ---------- cut points (AC-4) ----------

def compute_cut_points(means, facts):
    """{region: {size_t1_ml, size_t2_ml, hd95_p90_mm}} from non empty cases at pattern 1."""
    e1 = means["e1"]
    e1 = e1[e1["pattern_id"] == COMPLETE_PATTERN].set_index(["subject", "region"])["hd95_mm"]
    cuts, errors = {}, []
    for region in REGIONS:
        rf = facts[(facts["region"] == region) & ~facts["gt_empty"]].sort_values("subject")
        if len(rf) < 3:
            errors.append(f"{region}: {len(rf)} non empty subjects, need 3")
            continue
        t1, t2 = rf["true_ml"].quantile([1 / 3, 2 / 3])
        hd = e1.loc[[(s, region) for s in rf["subject"]]]
        cuts[region] = {"size_t1_ml": float(t1), "size_t2_ml": float(t2),
                        "hd95_p90_mm": float(hd.quantile(0.9))}
        if t1 == t2:
            errors.append(f"{region}: size_t1_ml equals size_t2_ml ({t1!r})")
    if errors:
        raise GuardError("cut points refused:\n  " + "\n  ".join(errors))
    return cuts


def cutpoints_doc(cuts, rec):
    """The cutpoints.json content: per region numbers, then the val provenance."""
    return {**{r: cuts[r] for r in REGIONS}, "compare_hash": rec["compare_hash"],
            "eval_sha256": {k: rec["eval_sha256"][k] for k in RUN_IDS},
            "git_commit": git_info()[0]}


def equal_cut_points(a, b):
    """AC-4: same per region numbers after a JSON round trip, same compare_hash and the same 12
    eval_sha256. git_commit is never compared."""
    a, b = json.loads(json.dumps(a)), json.loads(json.dumps(b))
    return (all(a.get(r) == b.get(r) for r in REGIONS)
            and a.get("compare_hash") == b.get("compare_hash")
            and a.get("eval_sha256") == b.get("eval_sha256"))


def cutpoints_status(doc):
    """'absent' or 'equal'. Raises GuardError when the file exists and differs."""
    if not CUTPOINTS.is_file():
        return "absent"
    try:
        old = json.loads(CUTPOINTS.read_text())
    except json.JSONDecodeError as e:
        raise GuardError(f"{CUTPOINTS} is not valid JSON: {e}") from e
    if not equal_cut_points(old, doc):
        raise GuardError(f"{CUTPOINTS} exists and differs from the fresh val cut points; "
                         "it is left unchanged")
    return "equal"


def git_ok(*args):
    """True when git, run in the folder of cutpoints.json, exits 0. Any git error is False."""
    try:
        done = subprocess.run(["git", *args], cwd=CUTPOINTS.parent, capture_output=True,
                              check=False)
    except OSError:
        return False
    return done.returncode == 0


def val_cut_points():
    """The val cut points computed fresh from compare-val, as a cutpoints.json document."""
    rec, frames = load_inputs("val")
    return cutpoints_doc(compute_cut_points(seed_average(frames), case_facts(frames)), rec)


def frozen_cut_points():
    """AC-5: {region: cut points} from cutpoints.json, only when it exists, is tracked by git, has no
    uncommitted or staged change, and gives equal cut points against compare-val. Raises GuardError
    otherwise. The file is only read, never written."""
    name = CUTPOINTS.name
    if not CUTPOINTS.is_file():
        raise GuardError(f"{CUTPOINTS} missing; run --fold val and commit it before the test run")
    if not git_ok("ls-files", "--error-unmatch", "--", name):
        raise GuardError(f"{CUTPOINTS} is not tracked by git; commit it before the test run")
    if not git_ok("diff", "--quiet", "HEAD", "--", name):
        raise GuardError(f"{CUTPOINTS} has an uncommitted or staged change; commit it or restore it")
    try:
        doc = json.loads(CUTPOINTS.read_text())
    except json.JSONDecodeError as e:
        raise GuardError(f"{CUTPOINTS} is not valid JSON: {e}") from e
    if not equal_cut_points(doc, val_cut_points()):
        raise GuardError(f"{CUTPOINTS} differs from the cut points computed fresh from compare-val")
    return {r: doc[r] for r in REGIONS}


# ---------- size strata (AC-7) ----------

def size_bin(true_ml, cut):
    if true_ml <= cut["size_t1_ml"]:
        return "small"
    return "medium" if true_ml <= cut["size_t2_ml"] else "large"


def bootstrap_settings():
    cfg = load_config(EVAL_CONFIG)["eval"]
    return int(cfg["bootstrap_resamples"]), int(cfg["seed"])


def size_strata_rows(levels, facts, cuts, resamples, seed):
    """arm rows (arm, region, level, bin), then diff rows (comparison, region, level, bin)."""
    members = {}  # (region, bin) -> subjects sorted as text, non empty cases only
    for region in REGIONS:
        rf = facts[(facts["region"] == region) & ~facts["gt_empty"]]
        for b in BINS:
            members[region, b] = sorted(s for s, v in zip(rf["subject"], rf["true_ml"])
                                        if size_bin(v, cuts[region]) == b)

    def values(arm, region, level, b):
        idx = [(s, region) for s in members[region, b]]
        return levels[arm].loc[idx, level].to_numpy(dtype=float) if idx else np.array([])

    arm_rows = []
    for arm in ARMS:
        for region in REGIONS:
            for level in LEVELS:
                for b in BINS:
                    v = values(arm, region, level, b)
                    arm_rows.append({"kind": "arm", "name": ARM_NAMES[arm], "region": region,
                                     "level": level, "bin": b, "n": len(v),
                                     "mean_dice": v.mean() if len(v) else None,
                                     "median_dice": float(np.median(v)) if len(v) else None})
    diff = {}
    for region in REGIONS:
        for level in LEVELS:
            for b in BINS:
                n = len(members[region, b])
                indices = bootstrap_indices(n, resamples, seed) if n >= 2 else None
                for name, first, second in COMPARISONS:
                    d = values(first, region, level, b) - values(second, region, level, b)
                    low, high = bootstrap_ci(d, indices, 0.95) if indices is not None else (None,
                                                                                            None)
                    diff[name, region, level, b] = {
                        "kind": "diff", "name": name, "region": region, "level": level, "bin": b,
                        "n": n, "mean_diff": d.mean() if n else None,
                        "median_diff": float(np.median(d)) if n else None,
                        "ci_low": low, "ci_high": high}
    diff_rows = [diff[name, region, level, b] for name, _, _ in COMPARISONS for region in REGIONS
                 for level in LEVELS for b in BINS]
    return arm_rows + diff_rows


# ---------- failure, empty truth, disagreement, worst (AC-6, AC-8 to AC-11) ----------

def _groups(cases):
    """(arm, region, pattern_id, non empty rows, empty rows) in the AC-17 order."""
    for arm in ARMS:
        df = cases[arm]
        for region in REGIONS:
            for pid in PATTERN_IDS:
                sel = df[(df["region"] == region) & (df["pattern_id"] == pid)]
                yield arm, region, pid, sel[~sel["gt_empty"]], sel[sel["gt_empty"]]


def failure_rows(cases, names):
    """AC-8, one row per (arm, region, pattern), non empty cases only."""
    rows = []
    for arm, region, pid, c, _ in _groups(cases):
        n, n_fail = len(c), int((c["dice"] < FAIL_DICE).sum())
        rows.append({"arm": ARM_NAMES[arm], "region": region, "pattern_id": pid,
                     "pattern_name": names[pid], "n": n, "n_fail": n_fail,
                     "n_fail_any_seed": int((c["dice_min"] < FAIL_DICE).sum()),
                     "rate": n_fail / n if n else None})
    return rows


def empty_truth_rows(cases, names):
    """AC-9, one row per (arm, region, pattern) with at least one empty truth case. Counts come from
    the raw pred_empty flags; mean_dice is a mean of a 0 or 1 quantity. No HD95."""
    rows = []
    for arm, region, pid, _, e in _groups(cases):
        if len(e):
            rows.append({"arm": ARM_NAMES[arm], "region": region, "pattern_id": pid,
                         "pattern_name": names[pid], "n_empty": len(e),
                         "n_all_seeds_empty": int(e["all_seeds_empty"].sum()),
                         "n_any_false_positive": int((~e["all_seeds_empty"]).sum()),
                         "mean_dice": e["dice"].mean()})
    return rows


def disagreement_rows(cases, names, cuts):
    """AC-10: Dice at least 0.5 but HD95 strictly above the val P90 of the region."""
    rows = []
    for arm, region, pid, c, _ in _groups(cases):
        n = len(c)
        flag = (c["dice"] >= FAIL_DICE) & (c["hd95_mm"] > cuts[region]["hd95_p90_mm"])
        rows.append({"arm": ARM_NAMES[arm], "region": region, "pattern_id": pid,
                     "pattern_name": names[pid], "n": n, "n_flag": int(flag.sum()),
                     "rate": int(flag.sum()) / n if n else None})
    return rows


def worst_rows(cases, cuts):
    """AC-11: per (arm, region), the 10 lowest seed averaged Dice at complete among non empty cases,
    ties broken by subject as text."""
    rows = []
    for arm in ARMS:
        df = cases[arm]
        for region in REGIONS:
            c = df[(df["region"] == region) & (df["pattern_id"] == COMPLETE_PATTERN)
                   & ~df["gt_empty"]]
            c = c.sort_values("subject", kind="mergesort").sort_values("dice", kind="mergesort")
            for rank, r in enumerate(c.head(WORST_N).itertuples(index=False), start=1):
                rows.append({"arm": ARM_NAMES[arm], "region": region, "rank": rank,
                             "subject": r.subject, "dice": r.dice, "hd95_mm": r.hd95_mm,
                             "true_ml": r.true_ml, "size_bin": size_bin(r.true_ml, cuts[region])})
    return rows


def worst_summary_rows(worst):
    """AC-11: per (arm, region, bin), how many of the worst subjects fall in that bin. Zeros kept."""
    return [{"arm": ARM_NAMES[arm], "region": region, "bin": b,
             "count": sum(1 for w in worst if (w["arm"], w["region"], w["size_bin"])
                          == (ARM_NAMES[arm], region, b))}
            for arm in ARMS for region in REGIONS for b in BINS]


def count_problems(n_cases, size, failure, empty, disagree, worst, summary):
    """Every broken AC-6 count, as text. Works on rows built here or read back from the CSVs (cells
    may be text), so the check script can reuse it. Empty list means every case is in exactly one
    place."""
    def key(r):
        return r["arm"], r["region"], int(r["pattern_id"])

    def nonempty(v):
        return v not in (None, "")

    problems = []
    expect = len(ARMS) * len(REGIONS) * len(PATTERN_IDS)
    for name, rows in (("failure_rates", failure), ("disagreement", disagree)):
        if len(rows) != expect:
            problems.append(f"{name}: {len(rows)} rows, expected {expect}")
    fail_n = {key(r): int(r["n"]) for r in failure}
    empty_n = {key(r): int(r["n_empty"]) for r in empty}
    for k in fail_n.keys() | empty_n.keys():
        if fail_n.get(k, 0) + empty_n.get(k, 0) != n_cases:
            problems.append(f"{k}: n {fail_n.get(k, 0)} + n_empty {empty_n.get(k, 0)} "
                            f"is not {n_cases}")
    for r in disagree:
        if int(r["n"]) != fail_n.get(key(r)):
            problems.append(f"{key(r)}: disagreement n {r['n']} differs from failure_rates")
    for r in empty:
        if int(r["n_all_seeds_empty"]) + int(r["n_any_false_positive"]) != int(r["n_empty"]):
            problems.append(f"{key(r)}: empty truth counts do not add up to n_empty")
    for r in failure:
        if int(r["n_fail"]) > int(r["n_fail_any_seed"]):
            problems.append(f"{key(r)}: n_fail above n_fail_any_seed")
    binned = {}
    for r in size:
        if r["kind"] == "arm":
            k = (r["name"], r["region"], r["level"])
            binned[k] = binned.get(k, 0) + int(r["n"])
    for (arm, region, level), n in binned.items():
        if n != fail_n.get((arm, region, COMPLETE_PATTERN)):
            problems.append(f"size_strata {arm} {region} {level}: {n} subjects over the bins, "
                            "differs from failure_rates at pattern 1")
    if len(summary) != len(ARMS) * len(REGIONS) * len(BINS):
        problems.append(f"worst_summary: {len(summary)} rows, expected 36")
    for arm in ARMS:
        for region in REGIONS:
            a = ARM_NAMES[arm]
            ranked = [w for w in worst if (w["arm"], w["region"]) == (a, region)]
            want = min(WORST_N, fail_n.get((a, region, COMPLETE_PATTERN), 0))
            counted = sum(int(s["count"]) for s in summary if (s["arm"], s["region"]) == (a, region))
            if len(ranked) != want or counted != want:
                problems.append(f"worst {a} {region}: {len(ranked)} ranked, {counted} in the "
                                f"summary, expected {want}")
            if any(not nonempty(w["subject"]) for w in ranked):
                problems.append(f"worst {a} {region}: a row has no subject")
    return problems


# ---------- claim map (AC-12) ----------

def claim_rows(lines, n_cases, source):
    """One claim map row per verdict line, nothing recomputed. Only group 3 of the line becomes the
    verdict; the bracket text (which holds p values) never reaches a column (AC-13). Raises
    GuardError on a line that does not match, a family with no test text, or a repeated line."""
    rows, errors, seen = [], [], set()
    for i, text in enumerate(lines, start=1):
        m = CLAIM_LINE.match(text)
        if m is None:
            errors.append(f"{source} line {i} does not match the verdict pattern: {text!r}")
            continue
        family, region, verdict, inside = m.groups()
        if family not in CLAIM_TEST:
            errors.append(f"{source} line {i}: {family} has no test text in the claim map rules")
            continue
        line = f"{family} {region}"
        if line in seen:
            errors.append(f"{source} line {i}: {line} appears twice")
        seen.add(line)
        rows.append({"line": line, "rq": "RQ1" if family.startswith("H1") else "RQ2",
                     "comparison": H1_COMPARISON.get(family, inside.split(",")[0].strip()),
                     "test": CLAIM_TEST[family], "n": n_cases, "verdict": verdict})
    if errors:
        raise GuardError("claim map refused:\n  " + "\n  ".join(errors))
    return rows


def claim_map(fold, n_cases):
    """RQ1 rows from rq1-<fold>.txt when it exists, then the verdict.txt rows (RQ order)."""
    verdict = CONFIRMATION / f"compare-{fold}" / "verdict.txt"
    if not verdict.is_file():
        raise GuardError(f"{verdict} missing")
    rq1 = CONFIRMATION / f"rq1-{fold}.txt"
    lines = rq1.read_text().splitlines() if rq1.is_file() else []
    rows = claim_rows(lines, n_cases, rq1.name) + claim_rows(
        verdict.read_text().splitlines(), n_cases, verdict.name)
    repeated = sorted({r["line"] for r in rows if sum(x["line"] == r["line"] for x in rows) > 1})
    if repeated:
        raise GuardError(f"claim map refused: {repeated} appear in both files")
    return rows


# ---------- writing (AC-15, AC-17) ----------

def cell(v):
    """%.6f floats, plain integers, empty for None or NaN (AC-17)."""
    if v is None:
        return ""
    if isinstance(v, (bool, np.bool_)):
        return str(bool(v))
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return "" if math.isnan(v) else f"{float(v):.6f}"
    return str(v)


def write_csv(path, columns, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(columns)
        for r in rows:
            w.writerow([cell(r.get(c)) for c in columns])


def prepare_output(fold, out, rerun_reason):
    """The output folder after the AC-15 rule, not yet created. Raises GuardError on a refusal.
    Mirrors E2: a finished folder needs --rerun-reason and is then moved aside, a reason on an
    unfinished folder is refused, and an unfinished folder is cleared so no stale file remains."""
    if out is not None:
        if out.exists() and (not out.is_dir() or any(out.iterdir())):
            raise GuardError(f"--out {out} must be absent or an empty folder")
        return out, None
    folder = RESULTS / fold
    old = load_run(folder) if (folder / "run.json").is_file() else None
    if old is not None and old.get("status") == "ok":
        if not rerun_reason:
            raise GuardError(f"{folder} is finished; give --rerun-reason to replace it")
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        return folder, folder.with_name(f"{folder.name}.superseded-{stamp}")
    if rerun_reason:
        raise GuardError(f"--rerun-reason replaces a finished folder, and {folder} is not one")
    return folder, "clear" if folder.exists() else None


def run(fold, out=None, rerun_reason=None):
    """The whole run. Every refusal comes before the output folder is touched."""
    # test: the frozen val cut points (AC-5), checked before the test evals are read
    cuts = frozen_cut_points() if fold == "test" else None
    rec, frames = load_inputs(fold)
    facts = case_facts(frames)
    means = seed_average(frames)
    names = pattern_names(frames)
    claims = claim_map(fold, rec["n_cases"])
    status = "frozen"
    if fold == "val":
        cuts = compute_cut_points(means, facts)
        doc = cutpoints_doc(cuts, rec)
        status = cutpoints_status(doc)
    resamples, seed = bootstrap_settings()
    folder, aside = prepare_output(fold, out, rerun_reason)

    if aside == "clear":
        shutil.rmtree(folder)
    elif aside is not None:
        folder.rename(aside)
        print(f"moved the finished folder to {aside.name}")
    folder.mkdir(parents=True, exist_ok=True)
    commit, dirty = git_info()
    record = RunRecord(folder, keys=RUN_JSON_KEYS, defaults={}, fold=fold, exploratory=True,
                       compare_id=rec.get("compare_id", f"compare-{fold}"),
                       compare_hash=rec["compare_hash"],
                       run_ids={k: rec["run_ids"][k] for k in RUN_IDS},
                       eval_sha256={k: rec["eval_sha256"][k] for k in RUN_IDS},
                       git_commit=commit, git_dirty=dirty, rerun_reason=rerun_reason)
    try:
        record.update(protocol_hash=protocol_hash())
        size = size_strata_rows(level_values(means), facts, cuts, resamples, seed)
        cases = with_facts(means, facts)
        failure = failure_rows(cases, names)
        empty = empty_truth_rows(cases, names)
        disagree = disagreement_rows(cases, names, cuts)
        worst = worst_rows(cases, cuts)
        summary = worst_summary_rows(worst)
        problems = count_problems(rec["n_cases"], size, failure, empty, disagree, worst, summary)
        if problems:
            raise RuntimeError("AC-6 counts broken:\n  " + "\n  ".join(problems))
        # written only once the counts pass, so a failed run leaves no cutpoints.json behind
        if fold == "val" and out is None and status == "absent":
            CUTPOINTS.write_text(json.dumps(doc, indent=2) + "\n")
            print(f"wrote {CUTPOINTS}")
        record.update(cutpoints_sha256=sha256_file(CUTPOINTS) if CUTPOINTS.is_file() else None)
        for name, columns, rows in (
                ("size_strata", SIZE_COLUMNS, size),
                ("failure_rates", FAILURE_COLUMNS, failure),
                ("empty_truth", EMPTY_COLUMNS, empty),
                ("disagreement", DISAGREE_COLUMNS, disagree),
                ("worst", WORST_COLUMNS, worst),
                ("worst_summary", WORST_SUMMARY_COLUMNS, summary),
                ("claim_map", CLAIM_COLUMNS, claims)):
            write_csv(folder / f"{name}.csv", columns, rows)
        record.update(status="ok")
    except BaseException:
        record.update(status="failed")
        raise
    finally:
        record.write()
    print(f"error analysis {fold}: ok, {folder}")
    print(f"git {commit}, compare_hash {rec['compare_hash']}")
    return folder


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--fold", required=True, choices=FOLDS)
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--rerun-reason", default=None)
    a = ap.parse_args(argv)
    try:
        run(a.fold, a.out, a.rerun_reason)
    except GuardError as e:
        print(f"ERROR: {e}")
        return 1
    return 0


if __name__ == "__main__":
    sys.exit(main())
