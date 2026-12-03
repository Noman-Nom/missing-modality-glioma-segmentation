"""Spec 0007 error analysis, build steps 1 to 5: toy truth on synthetic evals with a known answer.

The toy has 5 subjects. True volume per region is 1, 2, 3, 4 ml for the first four; the fifth has
5 ml in WT and TC and an empty ET. So ET has 4 non empty subjects with exact terciles 2 and 3, and
E1 seed averaged HD95 at pattern 1 of 10, 20, 30, 40 mm, whose linear P90 is 37.
"""
import ast
import csv
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from common.evaluation import METRIC_COLUMNS
from common.missing import PATTERNS

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "experiments" / "0008-error-analysis"


def load(name):
    spec = importlib.util.spec_from_file_location(f"ea_{name}", EXP / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ea = load("error_analysis")
mt = load("make_table")

SUBJECTS = ("00012", "00100", "00200", "00300", "00400")
EMPTY_ET = "00400"
ARM_DICE = {"e1": 0.75, "e3": 0.625, "e4": 0.6875, "e3b": 0.5625}
SEED_OFFSET = {42: -0.125, 43: 0.0, 44: 0.125}  # exact in binary, the seed mean is the arm value


def true_ml(subject, region):
    i = SUBJECTS.index(subject)
    if subject == EMPTY_ET:
        return 0.0 if region == "ET" else 5.0
    return float(i + 1)


def eval_rows(eval_id, arm, seed, ml_scale=1.0):
    rows = []
    for s in SUBJECTS:
        for pid in range(1, 16):
            for region in ("WT", "TC", "ET"):
                empty = s == EMPTY_ET and region == "ET"
                dice = 1.0 if empty else ARM_DICE[arm] + SEED_OFFSET[seed] - 0.01 * (pid > 1)
                hd = 0.0 if empty else 10.0 * (SUBJECTS.index(s) + 1)
                rows.append({"eval_id": eval_id, "case": f"BraTS-GLI-{s}-000", "subject": s,
                             "pattern_id": pid, "pattern_name": PATTERNS[pid].name,
                             "region": region, "dice": dice, "hd95_mm": hd, "sensitivity": 1.0,
                             "precision": 1.0, "gt_empty": empty, "pred_empty": empty,
                             "pred_ml": true_ml(s, region) * ml_scale,
                             "true_ml": true_ml(s, region) * ml_scale})
    return rows


# A toy verdict.txt in the shape compare_seeds.py writes: 18 lines, p values inside the brackets
VERDICT_WORDS = {"H2a": "supported", "H2b": "split", "H2c": "not supported", "H3a": "equivalent",
                 "H3b": "cost", "H4": "not supported"}
VERDICT_PAIR = {"H2a": "E3-E1", "H2b": "E4-E1", "H2c": "E4-E3", "H3a": "E3-E1", "H3b": "E4-E1",
                "H4": "E3b-E3"}
VERDICT_LINES = [f"{h} {g}: {VERDICT_WORDS[h]} ({VERDICT_PAIR[h]}, mean_diff=+0.010000, "
                 f"ci=[-0.001, +0.002], p_holm=1e-05, seeds_agree=3/3)"
                 for h in VERDICT_WORDS for g in ("WT", "TC", "ET")]
RQ1_LINES = [f"{h} {g}: agree, supported (seeds 42, 43, 44)" for h in ("H1a", "H1b")
             for g in ("WT", "TC", "ET")]


def write_metrics(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, METRIC_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture(autouse=True)
def no_writing(tmp_path, monkeypatch):
    """make_table's default folders point at tmp, so no test can write under the real writing/."""
    monkeypatch.setattr(mt, "OUT", tmp_path / "default-tables")
    monkeypatch.setattr(mt, "FIG_OUT", tmp_path / "default-figures")


def build_fold(conf, fold, ml_scale=1.0):
    """compare-<fold> with its 12 evals and verdict.txt; returns (compare folder, rec, run ids)."""
    compare = conf / f"compare-{fold}"
    compare.mkdir(parents=True)
    run_ids, hashes = {}, {}
    for arm in ea.ARMS:
        for seed in ea.SEEDS:
            key = f"{arm}_seed{seed}"
            rid = f"run-{key}"
            d = conf / "evals" / f"{rid}-{fold}"
            d.mkdir(parents=True)
            write_metrics(d / "metrics.csv", eval_rows(f"{rid}-{fold}", arm, seed, ml_scale))
            (d / "run.json").write_text(json.dumps({"status": "ok", "fold": fold}))
            run_ids[key], hashes[key] = rid, sha(d / "metrics.csv")
    rec = {"compare_id": f"compare-{fold}", "status": "ok", "fold": fold,
           "n_cases": len(SUBJECTS), "run_ids": run_ids, "eval_sha256": hashes,
           "compare_hash": ("c" if fold == "val" else "d") * 64}
    (compare / "run.json").write_text(json.dumps(rec))
    (compare / "verdict.txt").write_text("\n".join(VERDICT_LINES) + "\n")
    return compare, rec, run_ids


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """A toy results tree for fold val; returns a helper with the paths and a rehash function."""
    conf = tmp_path / "results" / "0007-confirmation"
    compare, rec, run_ids = build_fold(conf, "val")
    monkeypatch.setattr(ea, "CONFIRMATION", conf)
    monkeypatch.setattr(ea, "RESULTS", tmp_path / "results" / "0008-error-analysis")
    monkeypatch.setattr(ea, "CUTPOINTS", tmp_path / "cutpoints.json")

    class Toy:
        root = tmp_path
        confirmation = conf
        out = tmp_path / "results" / "0008-error-analysis" / "val"
        cut = tmp_path / "cutpoints.json"
        verdict = compare / "verdict.txt"
        rq1 = conf / "rq1-val.txt"

        @staticmethod
        def metrics(key):
            return conf / "evals" / f"{run_ids[key]}-val" / "metrics.csv"

        @staticmethod
        def edit(key, fn, rehash=True):
            """Rewrite one eval's metrics through fn(frame), then fix its hash unless told not to."""
            path = Toy.metrics(key)
            df = fn(pd.read_csv(path, dtype={"subject": str, "case": str}))
            df.to_csv(path, index=False, lineterminator="\n")
            if rehash:
                rec["eval_sha256"][key] = sha(path)
                (compare / "run.json").write_text(json.dumps(rec))

        @staticmethod
        def write_compare(**fields):
            (compare / "run.json").write_text(json.dumps(rec | fields))

    return Toy


def read_csv_rows(path):
    with open(path, newline="") as f:
        return list(csv.DictReader(f))


def refused(capsys, argv, words, toy):
    assert ea.main(argv) == 1
    assert words in capsys.readouterr().out
    assert not toy.out.exists()


# ---------- happy path ----------

# covers: AC-1, AC-4, AC-7, AC-13, AC-15
def test_val_run_writes_cut_points_strata_and_run_json(toy, capsys):
    assert ea.main(["--fold", "val"]) == 0
    rec = json.loads((toy.out / "run.json").read_text())
    assert rec["status"] == "ok" and rec["exploratory"] is True
    assert rec["cutpoints_sha256"] == sha(toy.cut)
    assert rec["protocol_hash"] == ea.protocol_hash()
    assert set(rec) == set(ea.RUN_JSON_KEYS)
    rows = read_csv_rows(toy.out / "size_strata.csv")
    assert len(rows) == 72 + 72
    header = (toy.out / "size_strata.csv").read_text().splitlines()[0]
    assert not any(w in header for w in ("p_", "stat", "wilcoxon"))
    doc = json.loads(toy.cut.read_text())
    assert set(doc) == {"WT", "TC", "ET", "compare_hash", "eval_sha256", "git_commit"}
    assert len(doc["eval_sha256"]) == 12


# covers: AC-4. ET: 4 non empty subjects, true_ml 1..4, E1 HD95 10..40 mm
def test_terciles_and_p90_on_known_values(toy):
    ea.main(["--fold", "val"])
    doc = json.loads(toy.cut.read_text())
    assert doc["ET"]["size_t1_ml"] == pytest.approx(2.0)
    assert doc["ET"]["size_t2_ml"] == pytest.approx(3.0)
    assert doc["ET"]["hd95_p90_mm"] == pytest.approx(37.0)
    # WT keeps the fifth subject: linear terciles of 1..5
    assert doc["WT"]["size_t1_ml"] == pytest.approx(1 + 4 / 3)
    assert doc["WT"]["size_t2_ml"] == pytest.approx(1 + 8 / 3)


# covers: AC-4. Full precision, no rounding
def test_cut_points_keep_full_precision(toy):
    ea.main(["--fold", "val"])
    doc = json.loads(toy.cut.read_text())
    expected = pd.Series([1.0, 2.0, 3.0, 4.0, 5.0]).quantile([1 / 3, 2 / 3]).tolist()
    assert [doc["WT"]["size_t1_ml"], doc["WT"]["size_t2_ml"]] == expected


# covers: AC-7
def test_a_value_on_a_cut_point_lands_in_the_lower_bin():
    cut = {"size_t1_ml": 2.0, "size_t2_ml": 3.0}
    assert ea.size_bin(2.0, cut) == "small"
    assert ea.size_bin(np.nextafter(2.0, 3.0), cut) == "medium"
    assert ea.size_bin(3.0, cut) == "medium"
    assert ea.size_bin(3.5, cut) == "large"


# covers: AC-2. Seeds 0.625, 0.75, 0.875 average to exactly 0.75
def test_seed_averaging_is_exact(toy):
    _, frames = ea.load_inputs("val")
    means = ea.seed_average(frames)
    e1 = means["e1"]
    assert set(e1.loc[(e1["pattern_id"] == 1) & (e1["subject"] != EMPTY_ET), "dice"]) == {0.75}


# covers: AC-1, AC-11 seed. Subject IDs stay text, so 00012 sorts before 00100
def test_subjects_stay_text(toy):
    _, frames = ea.load_inputs("val")
    subjects = frames["e1_seed42"]["subject"]
    assert all(isinstance(s, str) for s in subjects) and "00012" in set(subjects)
    assert sorted(set(subjects))[:2] == ["00012", "00100"]


# covers: AC-3, AC-7. E3 - E1 is -0.125 at complete and at incomplete in every non empty bin
def test_size_strata_values(toy):
    ea.main(["--fold", "val"])
    rows = read_csv_rows(toy.out / "size_strata.csv")
    diffs = [r for r in rows if r["kind"] == "diff" and r["name"] == "E3-E1"]
    assert {r["mean_diff"] for r in diffs if r["n"] != "0"} == {"-0.125000"}
    e1_inc = [r for r in rows if r["kind"] == "arm" and r["name"] == "E1"
              and r["level"] == "incomplete" and r["n"] != "0"]
    assert {r["mean_dice"] for r in e1_inc} == {"0.740000"}
    # ET: bins small {1, 2}, medium {3}, large {4}; the empty case is in none
    et = {r["bin"]: r for r in diffs if r["region"] == "ET" and r["level"] == "complete"}
    assert [et[b]["n"] for b in ea.BINS] == ["2", "1", "1"]
    assert et["small"]["ci_low"] != "" and et["medium"]["ci_low"] == ""
    arm = [r for r in rows if r["kind"] == "arm"]
    assert all(r["mean_diff"] == r["ci_low"] == "" for r in arm)
    assert all(r["mean_dice"] == r["median_dice"] == "" for r in rows if r["kind"] == "diff")


# covers: AC-7. A bin with n 0 still gets its rows, every value cell empty
def test_an_empty_bin_keeps_its_rows(toy):
    _, frames = ea.load_inputs("val")
    facts, means = ea.case_facts(frames), ea.seed_average(frames)
    cuts = {r: {"size_t1_ml": 0.5, "size_t2_ml": 100.0, "hd95_p90_mm": 1.0}
            for r in ("WT", "TC", "ET")}
    rows = ea.size_strata_rows(ea.level_values(means), facts, cuts, 50, 0)
    small = [r for r in rows if r["bin"] == "small"]
    assert len(small) == 48 and all(r["n"] == 0 for r in small)
    assert all(ea.cell(r.get(c)) == "" for r in small
               for c in ("mean_dice", "median_dice", "mean_diff", "median_diff", "ci_low"))


# covers: AC-7. One index matrix per bin, shared by the 4 comparisons
def test_bootstrap_matches_one_shared_index_matrix(toy):
    ea.main(["--fold", "val"])
    rows = read_csv_rows(toy.out / "size_strata.csv")
    r = next(r for r in rows if r["kind"] == "diff" and r["name"] == "E4-E3"
             and (r["region"], r["level"], r["bin"]) == ("ET", "complete", "small"))
    resamples, seed = ea.bootstrap_settings()
    idx = ea.bootstrap_indices(2, resamples, seed)
    low, high = ea.bootstrap_ci(np.array([0.0625, 0.0625]), idx, 0.95)
    assert (r["ci_low"], r["ci_high"]) == (f"{low:.6f}", f"{high:.6f}")


# covers: AC-17
def test_two_runs_give_byte_equal_csv(toy, tmp_path):
    assert ea.main(["--fold", "val", "--out", str(tmp_path / "a")]) == 0
    assert ea.main(["--fold", "val", "--out", str(tmp_path / "b")]) == 0
    names = sorted(f.name for f in (tmp_path / "a").glob("*.csv"))
    assert names == sorted(f"{n}.csv" for n in OUTPUT_TABLES)
    for name in names:
        a, b = (tmp_path / x / name for x in "ab")
        assert a.read_bytes() == b.read_bytes()
        assert b"\r\n" not in a.read_bytes()


# ---------- widen: failure, empty truth, disagreement, worst (AC-6, AC-8 to AC-11) ----------

OUTPUT_TABLES = ("size_strata", "failure_rates", "empty_truth", "disagreement", "worst",
                 "worst_summary", "claim_map")


def run_val(toy, tmp_path):
    out = tmp_path / "run"
    assert ea.main(["--fold", "val", "--out", str(out)]) == 0
    return {n: read_csv_rows(out / f"{n}.csv") for n in OUTPUT_TABLES}


def pick(rows, **match):
    return [r for r in rows if all(r[k] == str(v) for k, v in match.items())]


# covers: AC-6, AC-8. Row counts, and the n + n_empty rule with an empty ET case present
def test_every_case_lands_in_exactly_one_place(toy, tmp_path):
    t = run_val(toy, tmp_path)
    assert len(t["failure_rates"]) == len(t["disagreement"]) == 4 * 3 * 15
    assert len(t["empty_truth"]) == 4 * 15  # ET only, every arm and pattern
    assert {r["region"] for r in t["empty_truth"]} == {"ET"}
    for r in t["failure_rates"]:
        n_empty = sum(int(e["n_empty"]) for e in pick(t["empty_truth"], arm=r["arm"],
                      region=r["region"], pattern_id=r["pattern_id"]))
        assert int(r["n"]) + n_empty == len(SUBJECTS)
        assert r["n"] == ("4" if r["region"] == "ET" else "5")
    assert len(t["worst_summary"]) == 4 * 3 * 3


# covers: AC-17. Row order arm, region, pattern
def test_failure_rows_follow_the_fixed_order(toy, tmp_path):
    rows = run_val(toy, tmp_path)["failure_rates"]
    order = [(r["arm"], r["region"], int(r["pattern_id"])) for r in rows]
    assert order == [(a, g, p) for a in ("E1", "E3", "E4", "E3b") for g in ("WT", "TC", "ET")
                     for p in range(1, 16)]
    assert rows[0]["pattern_name"] == PATTERNS[1].name


# covers: AC-8, AC-19. E3 seed 42 at pattern 1 is exactly 0.5: not a failure in any seed.
# At patterns 2 to 15 it is 0.49, and E3b seed 42 is 0.4375: n_fail_any_seed catches a subject
# failing in one seed only, while the seed average (above 0.5) does not fail.
def test_dice_half_is_no_failure_and_one_seed_failures_are_caught(toy, tmp_path):
    rows = run_val(toy, tmp_path)["failure_rates"]
    e3_p1 = pick(rows, arm="E3", region="WT", pattern_id=1)[0]
    assert (e3_p1["n_fail"], e3_p1["n_fail_any_seed"]) == ("0", "0")
    e3_p2 = pick(rows, arm="E3", region="WT", pattern_id=2)[0]
    assert (e3_p2["n_fail"], e3_p2["n_fail_any_seed"], e3_p2["rate"]) == ("0", "5", "0.000000")
    e3b_et = pick(rows, arm="E3b", region="ET", pattern_id=1)[0]
    assert (e3b_et["n_fail"], e3b_et["n_fail_any_seed"]) == ("0", "4")
    assert all(r["n_fail_any_seed"] == "0" for r in pick(rows, arm="E1"))


# covers: AC-8, AC-11. A seed averaged Dice of exactly 0.5 is no failure; 0.25 is, and ranks first
def test_seed_averaged_failure_and_worst_order(toy, tmp_path):
    def set_dice(df):
        at = (df["region"] == "WT") & (df["pattern_id"] == 1)
        df.loc[at & (df["subject"] == "00012"), "dice"] = 0.5
        df.loc[at & (df["subject"] == "00100"), "dice"] = 0.25
        return df
    for seed in ea.SEEDS:
        toy.edit(f"e1_seed{seed}", set_dice)
    t = run_val(toy, tmp_path)
    r = pick(t["failure_rates"], arm="E1", region="WT", pattern_id=1)[0]
    assert (r["n_fail"], r["n_fail_any_seed"], r["rate"]) == ("1", "1", "0.200000")
    worst = pick(t["worst"], arm="E1", region="WT")
    assert [w["subject"] for w in worst] == ["00100", "00012", "00200", "00300", "00400"]
    assert [w["rank"] for w in worst] == ["1", "2", "3", "4", "5"]


# covers: AC-9. The toy predicts every empty ET case empty in every seed
def test_empty_truth_counts(toy, tmp_path):
    rows = run_val(toy, tmp_path)["empty_truth"]
    for r in rows:
        assert (r["n_empty"], r["n_all_seeds_empty"], r["n_any_false_positive"],
                r["mean_dice"]) == ("1", "1", "0", "1.000000")
    assert list(rows[0]) == ea.EMPTY_COLUMNS


# covers: AC-9. One seed predicting tumour on an empty case is a false positive, counted from the
# raw pred_empty flag (the Dice is left at 1.0, so a float test would miss it)
def test_one_seed_false_positive_is_counted_from_the_flag(toy, tmp_path):
    def fp(df):
        at = (df["subject"] == EMPTY_ET) & (df["region"] == "ET") & (df["pattern_id"] == 3)
        df.loc[at, "pred_empty"] = False
        return df
    toy.edit("e4_seed43", fp)
    rows = run_val(toy, tmp_path)["empty_truth"]
    hit = pick(rows, arm="E4", region="ET", pattern_id=3)[0]
    assert (hit["n_all_seeds_empty"], hit["n_any_false_positive"]) == ("0", "1")
    others = [r for r in rows if r is not hit]
    assert all(r["n_any_false_positive"] == "0" for r in others)


# covers: AC-10. HD95 10..50 mm per subject. Val P90 is 46 mm in WT and TC (the 50 mm subject is
# flagged) and 37 mm in ET (the 40 mm subject is flagged); every Dice is at least 0.5
def test_disagreement_flags_one_subject_per_region(toy, tmp_path):
    rows = run_val(toy, tmp_path)["disagreement"]
    for r in rows:
        assert r["n_flag"] == "1"
        assert r["rate"] == ("0.250000" if r["region"] == "ET" else "0.200000")


# covers: AC-10. A large HD95 with Dice below 0.5 is a failure, not a disagreement
def test_disagreement_needs_dice_at_least_half(toy, tmp_path):
    def low(df):
        at = (df["subject"] == "00400") & (df["region"] == "WT") & (df["pattern_id"] == 1)
        df.loc[at, "dice"] = 0.25
        return df
    for seed in ea.SEEDS:
        toy.edit(f"e3_seed{seed}", low)
    rows = run_val(toy, tmp_path)["disagreement"]
    assert pick(rows, arm="E3", region="WT", pattern_id=1)[0]["n_flag"] == "0"
    assert pick(rows, arm="E1", region="WT", pattern_id=1)[0]["n_flag"] == "1"


# covers: AC-11. Ties break by subject as text; the empty ET case is never ranked; the summary
# keeps zero bins. WT terciles of 1..5 ml are 2.33 and 3.67; ET terciles of 1..4 ml are 2 and 3
def test_worst_and_summary(toy, tmp_path):
    t = run_val(toy, tmp_path)
    wt = pick(t["worst"], arm="E4", region="WT")
    assert [w["subject"] for w in wt] == list(SUBJECTS)
    assert [w["size_bin"] for w in wt] == ["small", "small", "medium", "large", "large"]
    et = pick(t["worst"], arm="E4", region="ET")
    assert [w["subject"] for w in et] == list(SUBJECTS[:4])
    assert [w["size_bin"] for w in et] == ["small", "small", "medium", "large"]
    summary = {(r["region"], r["bin"]): r["count"] for r in pick(t["worst_summary"], arm="E4")}
    assert summary[("ET", "small")] == "2" and summary[("ET", "large")] == "1"
    assert summary[("WT", "large")] == "2"


# covers: AC-11. More than 10 subjects gives exactly 10 rows
def test_worst_keeps_ten():
    rows = [{"subject": f"{i:05d}", "region": "WT", "pattern_id": 1, "gt_empty": False,
             "dice": 0.5, "hd95_mm": 1.0, "true_ml": 1.0} for i in range(12, 0, -1)]
    cases = {arm: pd.DataFrame(rows) for arm in ea.ARMS}
    cuts = {r: {"size_t1_ml": 1.0, "size_t2_ml": 2.0} for r in ("WT", "TC", "ET")}
    worst = [w for w in ea.worst_rows(cases, cuts) if w["arm"] == "E1"]
    assert [w["subject"] for w in worst] == [f"{i:05d}" for i in range(1, 11)]


# covers: AC-6. The count check names a dropped case, and a broken count fails the run
def test_count_check_catches_a_dropped_case(toy, tmp_path, monkeypatch):
    t = run_val(toy, tmp_path)
    args = [t[n] for n in ("size_strata", "failure_rates", "empty_truth", "disagreement",
                           "worst", "worst_summary")]
    assert ea.count_problems(len(SUBJECTS), *args) == []
    args[2] = args[2][1:]  # drop one empty truth row: an ET case vanishes
    assert any("n_empty 0" in p for p in ea.count_problems(len(SUBJECTS), *args))
    monkeypatch.setattr(ea, "empty_truth_rows", lambda cases, names: [])
    with pytest.raises(RuntimeError, match="AC-6"):
        ea.main(["--fold", "val"])
    assert json.loads((toy.out / "run.json").read_text())["status"] == "failed"
    assert not (toy.out / "failure_rates.csv").exists()


# covers: AC-1. A flag that is not True or False is refused
def test_non_boolean_pred_empty_is_refused(toy, capsys):
    def bad(df):
        df["pred_empty"] = df["pred_empty"].astype(object)
        df.loc[0, "pred_empty"] = "maybe"
        return df
    toy.edit("e1_seed42", bad)
    refused(capsys, ["--fold", "val"], "pred_empty is not True or False", toy)


# ---------- refusals: exit 1 and write nothing ----------

# covers: AC-1
def test_hash_mismatch_is_refused(toy, capsys):
    toy.edit("e3_seed43", lambda df: df.assign(dice=df["dice"] * 0.5), rehash=False)
    refused(capsys, ["--fold", "val"], "sha256 differs", toy)
    assert not toy.cut.exists()


# covers: AC-1
def test_eval_not_ok_is_refused(toy, capsys):
    (toy.metrics("e4_seed44").parent / "run.json").write_text(json.dumps({"status": "failed"}))
    refused(capsys, ["--fold", "val"], "eval status is 'failed'", toy)


# covers: AC-1
def test_compare_not_ok_is_refused(toy, capsys):
    toy.write_compare(status="running")
    refused(capsys, ["--fold", "val"], "compare-val status", toy)


# covers: AC-1
@pytest.mark.parametrize(("fn", "words"), [
    (lambda df: df.iloc[:-1], "rows, expected"),
    (lambda df: df.assign(subject=df["subject"].mask(df.index == 0, "00999")),
     "6 subjects, expected 5"),
    (lambda df: df.assign(dice=df["dice"].where(df.index != 3)), "NaN dice"),
    (lambda df: df.assign(hd95_mm=df["hd95_mm"].where(df.index != 3)), "NaN hd95_mm"),
    (lambda df: df.assign(region=df["region"].replace("ET", "NCR")), "are not WT, TC, ET"),
    (lambda df: df.assign(pattern_id=df["pattern_id"].replace(15, 14)), "do not cover 1 to 15"),
    (lambda df: df.assign(subject=df["subject"].replace("00012", "00013")), "subject set differs"),
])
def test_bad_eval_shape_is_refused(toy, capsys, fn, words):
    toy.edit("e3b_seed42", fn)
    refused(capsys, ["--fold", "val"], words, toy)


# covers: AC-1. Run ids are taken by key, never by folder glob
def test_missing_run_id_key_is_refused(toy, capsys):
    toy.write_compare(run_ids={"e1_seed42": "x"})
    refused(capsys, ["--fold", "val"], "lacks run ids", toy)


# covers: AC-2
def test_true_ml_across_evals_is_refused(toy, capsys):
    toy.edit("e4_seed42", lambda df: df.assign(true_ml=df["true_ml"] + 0.01 * (df["subject"] ==
                                                                              "00100")))
    refused(capsys, ["--fold", "val"], "true_ml differs", toy)


# covers: AC-2
def test_gt_empty_within_an_eval_is_refused(toy, capsys):
    def flip(df):
        df.loc[(df["subject"] == EMPTY_ET) & (df["region"] == "ET") & (df["pattern_id"] == 7),
               "gt_empty"] = False
        return df
    toy.edit("e1_seed43", flip)
    refused(capsys, ["--fold", "val"], "differs across the patterns", toy)


# covers: AC-4. A different cut point file is refused and left unchanged
def test_different_cut_points_are_refused(toy, capsys):
    assert ea.main(["--fold", "val", "--out", str(toy.root / "first")]) == 0
    assert not toy.cut.exists()  # --out never writes cutpoints.json
    ea.main(["--fold", "val"])
    doc = json.loads(toy.cut.read_text())
    doc["ET"]["size_t1_ml"] = 2.0000001
    toy.cut.write_text(json.dumps(doc))
    before = toy.cut.read_bytes()
    assert ea.main(["--fold", "val", "--rerun-reason", "again"]) == 1
    assert "differs from the fresh val cut points" in capsys.readouterr().out
    assert toy.cut.read_bytes() == before


# covers: AC-4. Equal numbers with another git_commit go on
def test_equal_cut_points_with_another_commit_pass(toy):
    ea.main(["--fold", "val"])
    doc = json.loads(toy.cut.read_text())
    toy.cut.write_text(json.dumps(doc | {"git_commit": "0" * 40}))
    assert ea.main(["--fold", "val", "--rerun-reason", "after the commit"]) == 0


# covers: AC-4
def test_fewer_than_three_subjects_is_refused(toy, capsys):
    def empty_et(df):
        df.loc[(df["region"] == "ET") & df["subject"].isin(["00012", "00100"]),
               ["gt_empty", "true_ml"]] = [True, 0.0]
        return df
    for key in ea.RUN_IDS:
        toy.edit(key, empty_et)
    refused(capsys, ["--fold", "val"], "ET: 2 non empty subjects", toy)


# covers: AC-4. Equal size cut points
def test_equal_size_cut_points_are_refused(toy, capsys):
    for key in ea.RUN_IDS:
        toy.edit(key, lambda df: df.assign(true_ml=df["true_ml"].where(df["region"] != "TC", 2.0)))
    refused(capsys, ["--fold", "val"], "TC: size_t1_ml equals size_t2_ml", toy)


# covers: AC-15
def test_finished_folder_needs_a_reason(toy, capsys):
    assert ea.main(["--fold", "val"]) == 0
    assert ea.main(["--fold", "val"]) == 1
    assert "give --rerun-reason" in capsys.readouterr().out
    assert ea.main(["--fold", "val", "--rerun-reason", "fixed a typo"]) == 0
    assert json.loads((toy.out / "run.json").read_text())["rerun_reason"] == "fixed a typo"
    assert len(list(toy.out.parent.glob("val.superseded-*"))) == 1


# covers: AC-15
def test_reason_on_an_unfinished_folder_is_refused(toy, capsys):
    refused(capsys, ["--fold", "val", "--rerun-reason", "why"], "is not one", toy)


# covers: AC-15. A failed folder is cleared, so no stale file survives
def test_failed_folder_is_cleared_and_rerun(toy):
    toy.out.mkdir(parents=True)
    (toy.out / "run.json").write_text(json.dumps({"status": "failed"}))
    (toy.out / "stale.csv").write_text("x\n")
    assert ea.main(["--fold", "val"]) == 0
    assert not (toy.out / "stale.csv").exists()


# covers: AC-15. A crash mid run leaves status failed
def test_crash_mid_run_marks_failed(toy, monkeypatch):
    def boom(*a, **k):
        raise RuntimeError("boom")
    monkeypatch.setattr(ea, "size_strata_rows", boom)
    with pytest.raises(RuntimeError):
        ea.main(["--fold", "val"])
    assert json.loads((toy.out / "run.json").read_text())["status"] == "failed"


# covers: AC-15
def test_out_must_be_empty(toy, capsys, tmp_path):
    busy = tmp_path / "busy"
    busy.mkdir()
    (busy / "x").write_text("x")
    assert ea.main(["--fold", "val", "--out", str(busy)]) == 1
    assert "must be absent or an empty folder" in capsys.readouterr().out


# ---------- the test fold guard (AC-5) ----------

# Test subjects have 3 times the val volumes, so cut points computed on test would bin them
# differently from the frozen val numbers: WT val cuts are 2.33 and 3.67 ml, test WT is 3 to 15 ml.
TEST_ML_SCALE = 3.0


def git(root, *args):
    return subprocess.run(["git", "-c", "user.name=t", "-c", "user.email=t@example.org",
                           "-c", "commit.gpgsign=false", *args], cwd=root, check=True,
                          capture_output=True, text=True)


def commit_cut(toy, message="freeze"):
    git(toy.root, "add", "cutpoints.json")
    git(toy.root, "commit", "-q", "--no-verify", "-m", message)


@pytest.fixture
def frozen(toy):
    """toy plus compare-test and rq1-test.txt, after a val run whose cutpoints.json is committed in a
    git repo at the toy root."""
    build_fold(toy.confirmation, "test", TEST_ML_SCALE)
    (toy.confirmation / "rq1-test.txt").write_text("\n".join(RQ1_LINES) + "\n")
    assert ea.main(["--fold", "val"]) == 0
    git(toy.root, "init", "-q")
    commit_cut(toy)
    toy.test_out = toy.out.parent / "test"
    return toy


def refused_on_test(capsys, toy, words):
    before = toy.cut.read_bytes() if toy.cut.exists() else None
    assert ea.main(["--fold", "test"]) == 1
    assert words in capsys.readouterr().out
    assert not (toy.out.parent / "test").exists()
    assert (toy.cut.read_bytes() if toy.cut.exists() else None) == before


# covers: AC-5, AC-12. The test run bins with the frozen val numbers and never writes the file
def test_test_run_uses_the_frozen_cut_points(frozen):
    before = frozen.cut.read_bytes()
    assert ea.main(["--fold", "test"]) == 0
    assert frozen.cut.read_bytes() == before
    rec = json.loads((frozen.test_out / "run.json").read_text())
    assert (rec["fold"], rec["status"], rec["exploratory"]) == ("test", "ok", True)
    assert rec["cutpoints_sha256"] == sha(frozen.cut)
    assert rec["compare_hash"] == "d" * 64
    size = read_csv_rows(frozen.test_out / "size_strata.csv")
    n = {(r["region"], r["bin"]): int(r["n"]) for r in size
         if (r["kind"], r["name"], r["level"]) == ("arm", "E1", "complete")}
    # val WT cuts 2.33, 3.67: test WT 3 is medium, 6 to 15 large (test cuts would give 2, 1, 2)
    assert [n[("WT", b)] for b in ea.BINS] == [0, 1, 4]
    # val ET cuts 2, 3: test ET 3 is medium, 6 to 12 large
    assert [n[("ET", b)] for b in ea.BINS] == [0, 1, 3]
    assert len(read_csv_rows(frozen.test_out / "claim_map.csv")) == 24


# covers: AC-5
def test_test_run_without_cut_points_is_refused(toy, capsys):
    build_fold(toy.confirmation, "test", TEST_ML_SCALE)
    refused_on_test(capsys, toy, "missing; run --fold val and commit it")


# covers: AC-5
def test_untracked_cut_points_are_refused(toy, capsys):
    build_fold(toy.confirmation, "test", TEST_ML_SCALE)
    assert ea.main(["--fold", "val"]) == 0
    git(toy.root, "init", "-q")
    refused_on_test(capsys, toy, "is not tracked by git")


# covers: AC-5. An edit in the working tree, then the same edit staged
@pytest.mark.parametrize("stage", [False, True], ids=["unstaged", "staged"])
def test_changed_cut_points_are_refused(frozen, capsys, stage):
    frozen.cut.write_text(frozen.cut.read_text() + "\n")
    if stage:
        git(frozen.root, "add", "cutpoints.json")
    refused_on_test(capsys, frozen, "has an uncommitted or staged change")


# covers: AC-5. Committed but not equal to a fresh computation from compare-val
def test_committed_different_cut_points_are_refused(frozen, capsys):
    doc = json.loads(frozen.cut.read_text())
    doc["WT"]["size_t2_ml"] += 1e-9
    frozen.cut.write_text(json.dumps(doc, indent=2) + "\n")
    commit_cut(frozen, "edit")
    refused_on_test(capsys, frozen, "differs from the cut points computed fresh from compare-val")


# covers: AC-5. Another val eval behind compare-val makes the committed file stale
def test_cut_points_from_other_val_evals_are_refused(frozen, capsys):
    frozen.edit("e1_seed42", lambda df: df.assign(hd95_mm=df["hd95_mm"] + 8.0))
    refused_on_test(capsys, frozen, "differs from the cut points computed fresh from compare-val")


# covers: AC-4, AC-5, AC-19. Committed in a later commit with another git_commit: still equal
def test_another_git_commit_passes_the_test_guard(frozen):
    doc = json.loads(frozen.cut.read_text())
    frozen.cut.write_text(json.dumps(doc | {"git_commit": "0" * 40}, indent=2) + "\n")
    commit_cut(frozen, "later commit")
    assert ea.main(["--fold", "test"]) == 0


# covers: AC-15. The test fold keeps the finished folder rule
def test_finished_test_folder_needs_a_reason(frozen, capsys):
    assert ea.main(["--fold", "test"]) == 0
    assert ea.main(["--fold", "test"]) == 1
    assert "give --rerun-reason" in capsys.readouterr().out


# ---------- the size table (AC-13, AC-16) ----------

# covers: AC-13, AC-16
def test_size_table(toy, tmp_path):
    ea.main(["--fold", "val"])
    out = tmp_path / "tables"
    assert mt.main(["--fold", "val", "--run", str(toy.out), "--out-dir", str(out)]) == 0
    tex = (out / "0008-error-analysis-val-size.tex").read_text()
    assert r"\caption{Exploratory, post hoc:" in tex
    assert r"\label{tab:error-analysis-val-size}" in tex
    assert tex.count(r"\\") == 1 + 18
    assert not any(s in tex for s in SUBJECTS)
    assert "-0.125" in tex


# covers: AC-17, AC-18. The .tex holds no git commit, so a rerun at a later commit is byte equal
def test_size_table_ignores_the_git_commit(toy, tmp_path):
    ea.main(["--fold", "val"])
    rec = json.loads((toy.out / "run.json").read_text())
    other = tmp_path / "other"
    other.mkdir()
    for path in toy.out.glob("*.csv"):
        (other / path.name).write_bytes(path.read_bytes())
    (other / "run.json").write_text(json.dumps(rec | {"git_commit": "0" * 40}))
    for name, folder in (("a", toy.out), ("b", other)):
        mt.main(["--fold", "val", "--run", str(folder), "--out-dir", str(tmp_path / name),
                 "--fig-dir", str(tmp_path / name / "figures")])
    for sub in ("", "figures"):
        for a in (tmp_path / "a" / sub).glob("*.*"):
            assert a.read_bytes() == (tmp_path / "b" / sub / a.name).read_bytes(), a.name


# covers: AC-16
def test_size_table_refuses_an_unfinished_run(toy, tmp_path):
    toy.out.mkdir(parents=True)
    (toy.out / "run.json").write_text(json.dumps({"status": "failed", "fold": "val"}))
    with pytest.raises(SystemExit, match="expected 'ok'"):
        mt.main(["--fold", "val", "--run", str(toy.out), "--out-dir", str(tmp_path)])


# ---------- claim map (AC-12) ----------

# covers: AC-12, AC-13. Val without rq1-val.txt: 18 rows, verdicts verbatim, no p value anywhere
def test_claim_map_on_val(toy, tmp_path):
    t = run_val(toy, tmp_path)
    rows = t["claim_map"]
    assert len(rows) == 18
    assert list(rows[0]) == ea.CLAIM_COLUMNS
    assert [r["line"] for r in rows[:3]] == ["H2a WT", "H2a TC", "H2a ET"]
    assert {r["rq"] for r in rows} == {"RQ2"} and {r["n"] for r in rows} == {"5"}
    h4 = pick(rows, line="H4 ET")[0]
    assert h4["comparison"] == "E3b-E3" and h4["verdict"] == "not supported"
    assert h4["test"] == ea.CLAIM_TEST["H4"]
    assert pick(rows, line="H2b TC")[0]["verdict"] == "split"
    text = (tmp_path / "run" / "claim_map.csv").read_text()
    assert "p_holm" not in text and "mean_diff" not in text


# covers: AC-12. With rq1-<fold>.txt: 24 rows, RQ1 first, H1 comparison and seed rule fixed
def test_claim_map_with_rq1(toy):
    toy.rq1.write_text("\n".join(RQ1_LINES) + "\n")
    rows = ea.claim_map("val", 5)
    assert len(rows) == 24
    assert [r["rq"] for r in rows] == ["RQ1"] * 6 + ["RQ2"] * 18
    assert rows[0]["comparison"] == "E1, patterns 2 to 15 vs 1"
    assert rows[3]["comparison"] == "E1, the 4 single missing patterns"
    assert rows[0]["verdict"] == "agree, supported"
    assert "All 3 E1 seeds must agree" in rows[0]["test"]


# covers: AC-12. One claim map line per verdict word either script can write
@pytest.mark.parametrize(("text", "verdict", "comparison"), [
    ("H2a WT: supported (E3-E1, mean_diff=+0.1, p_holm=1e-05, seeds_agree=3/3)", "supported",
     "E3-E1"),
    ("H2c TC: not supported (E4-E3, mean_diff=-0.1, p_holm=0.2, seeds_agree=0/3)",
     "not supported", "E4-E3"),
    ("H2b ET: split (E4-E1, mean_diff=+0.1, p_holm=1e-05, seeds_agree=2/3)", "split", "E4-E1"),
    ("H3a WT: equivalent (E3-E1, ci=[-0.01, +0.01], seeds_agree=3/3)", "equivalent", "E3-E1"),
    ("H3b TC: cost (E4-E1, ci=[-0.03, -0.02], seeds_agree=3/3)", "cost", "E4-E1"),
    ("H3a ET: gain (E3-E1, ci=[+0.02, +0.03], seeds_agree=3/3)", "gain", "E3-E1"),
    ("H3b WT: inconclusive (E4-E1, ci=[-0.03, +0.01], seeds_agree=3/3)", "inconclusive",
     "E4-E1"),
    ("H4 ET: supported (E3b-E3, complete_p=1e-05, primary_ci90_low=-0.01)", "supported",
     "E3b-E3"),
    ("H1a WT: agree, supported (seeds 42, 43, 44)", "agree, supported",
     "E1, patterns 2 to 15 vs 1"),
    ("H1b TC: agree, not supported (seeds 42, 43, 44)", "agree, not supported",
     "E1, the 4 single missing patterns"),
    (("H1a ET: split, claim not made (seed 42 supported, seed 43 not supported, seed 44 "
      "supported)"), "split, claim not made", "E1, patterns 2 to 15 vs 1"),
])
def test_every_verdict_word(text, verdict, comparison):
    (row,) = ea.claim_rows([text], 7, "toy")
    assert row["verdict"] == verdict and row["comparison"] == comparison and row["n"] == 7


# covers: AC-12. A bad line refuses the run before anything is written
@pytest.mark.parametrize(("line", "words"), [
    ("H2a WT supported (E3-E1)", "does not match"),
    ("H2a XX: supported (E3-E1)", "does not match"),
    ("H5 WT: supported (E3-E1)", "no test text"),
    ("", "does not match"),
    (VERDICT_LINES[0], "appears twice"),
])
def test_bad_verdict_line_is_refused(toy, capsys, line, words):
    toy.verdict.write_text("\n".join(VERDICT_LINES + [line]) + "\n")
    refused(capsys, ["--fold", "val"], words, toy)
    assert not toy.cut.exists()


# covers: AC-12
def test_missing_verdict_is_refused(toy, capsys):
    toy.verdict.unlink()
    refused(capsys, ["--fold", "val"], "verdict.txt missing", toy)


# covers: AC-12. A line in both files would give one claim two rows
def test_line_in_both_files_is_refused(toy, capsys):
    toy.rq1.write_text(VERDICT_LINES[0] + "\n")
    refused(capsys, ["--fold", "val"], "appear in both files", toy)


# ---------- all tables, figure CSVs and pgfplots files (AC-16) ----------

TABLES = ("size", "failure", "empty", "disagree", "worst-summary", "claims")
FIGURES = ("size", "failure")


def make_all(toy, tmp_path, name="w"):
    if not toy.out.exists():
        assert ea.main(["--fold", "val"]) == 0
    tables, figures = tmp_path / name / "tables", tmp_path / name / "figures"
    assert mt.main(["--fold", "val", "--run", str(toy.out), "--out-dir", str(tables),
                    "--fig-dir", str(figures)]) == 0
    return tables, figures


def table_text(folder, name):
    return (folder / f"0008-error-analysis-val-{name}.tex").read_text()


# covers: AC-13, AC-16. Every file written, captions, labels, no subject ID, no worst.csv needed
def test_every_table_and_figure_is_written(toy, tmp_path):
    ea.main(["--fold", "val"])
    (toy.out / "worst.csv").unlink()  # make_table never reads the one file with subject IDs
    tables, figures = make_all(toy, tmp_path)
    assert sorted(p.name for p in tables.iterdir()) == sorted(
        f"0008-error-analysis-val-{n}.tex" for n in TABLES)
    assert sorted(p.name for p in figures.iterdir()) == sorted(
        f"0008-error-analysis-val-{n}.{x}" for n in FIGURES for x in ("csv", "tex"))
    for name in TABLES:
        tex = table_text(tables, name)
        assert rf"\label{{tab:error-analysis-val-{name}}}" in tex
        assert tex.count(r"\begin{table}") == 1
        start = r"\caption{Claim map:" if name == "claims" else r"\caption{Exploratory, post hoc:"
        assert start in tex
    for path in [*tables.iterdir(), *figures.iterdir()]:
        text = path.read_text()
        assert not any(s in text for s in SUBJECTS), path.name
    for name in FIGURES:
        tex = (figures / f"0008-error-analysis-val-{name}.tex").read_text()
        assert r"\begin{tikzpicture}" in tex and r"\caption" not in tex
        assert r"\begin{figure}" not in tex and tex.count(r"\begin{axis}") == 3


# covers: AC-16. Rows and cells of the failure, disagreement, empty and worst summary tables
def test_table_rows_and_cells(toy, tmp_path):
    tables, _ = make_all(toy, tmp_path)
    failure = table_text(tables, "failure")
    assert failure.count(r"\\") == 2 + 15
    # E1 seed 42 at pattern 2: 0.75 - 0.125 - 0.01 is above 0.5, so 0 failures in every cell
    assert r"2 & T1ce+T2+FLAIR & 0 (0)" in failure
    # E3b seed 42: 0.5625 - 0.125 is below 0.5, so every non empty subject fails in one seed
    assert "0 (4)" in failure and "0 (5)" in failure
    assert "WT 5, TC 5, ET 4" in failure
    empty = table_text(tables, "empty")
    assert empty.count(r"\\") == 2 + 15
    assert r"ET & 1 & T1+T1ce+T2+FLAIR & 1 / 1 & 0" in empty
    assert table_text(tables, "disagree").count(r"\\") == 2 + 15
    summary = table_text(tables, "worst-summary")
    assert summary.count(r"\\") == 1 + 12
    # ET non empty volumes 1, 2, 3, 4 ml, cut points 2 and 3: small holds 1 and 2 ml
    assert r"E1 & ET & 2 & 1 & 1 \\" in summary


# covers: AC-16. The claim map table: % escaped, n in the caption, the n column left out
def test_claims_table(toy, tmp_path):
    tables, _ = make_all(toy, tmp_path)
    tex = table_text(tables, "claims")
    assert r"$n = 5$ subjects" in tex
    assert r"95\% bootstrap CI" in tex and r"90\% CI" in tex
    assert "95% " not in tex.replace(r"\%", "")
    assert r"Line & RQ & Comparison & Test & Verdict \\" in tex
    assert tex.count(r"\\") == 1 + 18
    assert r"\resizebox" not in tex


# covers: AC-16. An empty_truth.csv with no rows still gives a table that compiles
def test_empty_table_without_rows():
    rec = {"fold": "val", "compare_id": "compare-val", "compare_hash": "c", "cutpoints_sha256": "s"}
    tex = mt.empty_table([], rec)
    assert r"\multicolumn{11}{c}{No subject has an empty region.} \\" in tex


# covers: AC-16. Figure CSVs hold aggregates in %.6f; an empty bin is a gap (nan), not a zero
def test_figure_data(toy, tmp_path):
    _, figures = make_all(toy, tmp_path)
    size = read_csv_rows(figures / "0008-error-analysis-val-size.csv")
    assert list(size[0]) == ["region", "bin", "n", "E1", "E3", "E4", "E3b"]
    assert len(size) == 9 and pick(size, region="ET", bin="small")[0]["E1"] == "0.750000"
    failure = read_csv_rows(figures / "0008-error-analysis-val-failure.csv")
    assert len(failure) == 45
    assert pick(failure, region="WT", pattern_id=1)[0]["E3b"] == "0.000000"
    size_rows = [{"kind": "arm", "name": a, "region": g, "level": "complete", "bin": b,
                  "n": "0", "mean_dice": ""} for a in mt.ARMS for g in mt.REGIONS for b in mt.BINS]
    header, data = mt.size_figure_data(size_rows)
    rec = {"fold": "val", "compare_id": "compare-val", "compare_hash": "c", "cutpoints_sha256": "s"}
    tikz = mt.panels(rec, header, data, lambda row: mt.BINS.index(row[1]), "xmin=0", "Dice")
    assert "(0,nan)" in tikz and "unbounded coords=jump" in tikz


# covers: AC-17. Two make_table runs on the same folder give byte equal files
def test_tables_and_figures_are_byte_equal(toy, tmp_path):
    a = make_all(toy, tmp_path, "a")
    b = make_all(toy, tmp_path, "b")
    for fa, fb in zip(a, b, strict=True):
        for path in fa.iterdir():
            assert path.read_bytes() == (fb / path.name).read_bytes(), path.name


# covers: AC-16
def test_make_table_refuses_a_wrong_claim_count(toy, tmp_path):
    ea.main(["--fold", "val"])
    path = toy.out / "claim_map.csv"
    path.write_text("".join(path.read_text().splitlines(keepends=True)[:-1]))
    with pytest.raises(SystemExit, match="expected 18 or 24"):
        make_all(toy, tmp_path)


# ---------- the check (AC-18) ----------

chk = load("check_error_analysis")


@pytest.fixture
def checked(toy, monkeypatch, tmp_path):
    """toy with the check bound to the same patched modules, and a writing/ folder in tmp."""
    monkeypatch.setattr(chk, "ea", ea)
    monkeypatch.setattr(chk, "mt", mt)
    toy.writing = tmp_path / "writing"
    return toy


def write_tables(toy, fold):
    assert mt.main(["--fold", fold, "--run", str(toy.out.parent / fold), "--out-dir",
                    str(toy.writing / "tables"), "--fig-dir", str(toy.writing / "figures")]) == 0


def run_check(toy, fold, capsys):
    code = chk.main(["--fold", fold, "--run", str(toy.out.parent / fold), "--writing",
                     str(toy.writing)])
    return code, capsys.readouterr().out


def finished_val(toy, capsys, tables=True):
    assert ea.main(["--fold", "val"]) == 0
    if tables:
        write_tables(toy, "val")
    capsys.readouterr()


# covers: AC-18, AC-17
def test_check_passes_on_val(checked, capsys):
    finished_val(checked, capsys)
    code, out = run_check(checked, "val", capsys)
    assert (code, out.splitlines()[-1].startswith("PASS")) == (0, True), out


# covers: AC-18, AC-5. The check passes on a test run made with the frozen cut points
def test_check_passes_on_test(frozen, monkeypatch, tmp_path, capsys):
    monkeypatch.setattr(chk, "ea", ea)
    monkeypatch.setattr(chk, "mt", mt)
    frozen.writing = tmp_path / "writing"
    assert ea.main(["--fold", "test"]) == 0
    write_tables(frozen, "test")
    code, out = run_check(frozen, "test", capsys)
    assert code == 0, out


def edit_csv(path, fn):
    rows = read_csv_rows(path)
    columns = list(rows[0])
    rows = fn(rows)
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, columns, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def set_run_json(toy, **fields):
    path = toy.out / "run.json"
    path.write_text(json.dumps(json.loads(path.read_text()) | fields))


# covers: AC-18. Each problem is named
@pytest.mark.parametrize("break_it, words", [
    (lambda t: edit_csv(t.out / "failure_rates.csv",
                        lambda rows: [r | {"rate": "0.123456"} if i == 0 else r
                                      for i, r in enumerate(rows)]),
     "failure_rates.csv differs from a fresh run"),
    (lambda t: edit_csv(t.out / "failure_rates.csv", lambda rows: rows[1:]),
     "failure_rates: 179 rows, expected 180"),
    (lambda t: set_run_json(t, cutpoints_sha256="0" * 64), "cutpoints_sha256 differs"),
    (lambda t: set_run_json(t, eval_sha256={k: "0" * 64 for k in ea.RUN_IDS}),
     "e1_seed42: eval_sha256 differs from compare-val/run.json"),
    (lambda t: set_run_json(t, status="failed"), "status is 'failed'"),
    (lambda t: set_run_json(t, exploratory=False), "exploratory is not true"),
    (lambda t: (t.writing / "tables" / "0008-error-analysis-val-size.tex").write_text("x\n"),
     "0008-error-analysis-val-size.tex differs from a fresh run"),
    (lambda t: (t.writing / "figures" / "0008-error-analysis-val-failure.csv").write_text("x\n"),
     "0008-error-analysis-val-failure.csv differs from a fresh run"),
], ids=["csv", "rows", "cutpoints", "inputs", "status", "exploratory", "stale table",
        "stale figure"])
def test_check_names_each_problem(checked, capsys, break_it, words):
    finished_val(checked, capsys)
    break_it(checked)
    code, out = run_check(checked, "val", capsys)
    assert code == 1
    assert words in out
    assert "PASS" not in out


# covers: AC-18. The check runs before make_table.py (spec build step 6): no writing/ files is fine
def test_check_passes_before_the_tables_exist(checked, capsys):
    finished_val(checked, capsys, tables=False)
    code, out = run_check(checked, "val", capsys)
    assert code == 0, out
    assert not checked.writing.exists()


# covers: AC-18. A metrics file changed behind the compare is caught by its hash
def test_check_catches_a_changed_metrics_file(checked, capsys):
    finished_val(checked, capsys)
    checked.edit("e3_seed43", lambda df: df, rehash=False)  # rewritten, so the bytes may differ
    with open(checked.metrics("e3_seed43"), "a") as f:
        f.write("\n")
    code, out = run_check(checked, "val", capsys)
    assert code == 1
    assert "e3_seed43: metrics.csv sha256 differs" in out


# covers: AC-13, AC-18
def test_header_check(tmp_path):
    bad, good = tmp_path / "bad.csv", tmp_path / "good.csv"
    bad.write_text("arm,p_holm,wilcoxon_w,Stat\nE1,0.1,3,2\n")
    good.write_text("arm,n,mean_dice\nE1,3,0.5\n")
    assert len(chk.header_problems([bad])) == 3
    assert chk.header_problems([good]) == []


# covers: AC-16, AC-18. Subject IDs as whole tokens in generated files, case IDs anywhere
def test_subject_scan(checked, capsys):
    finished_val(checked, capsys)
    w = checked.writing
    assert chk.subject_problems("val", w) == []
    (w / "refs.bib").write_text("doi = {10.1038/s41592-020-00012-z}\n")  # hand written, not scanned
    (w / "tables" / "float.tex").write_text("0.000120 & 1.000123 \\\\\n")  # floats are not IDs
    assert chk.subject_problems("val", w) == []
    (w / "tables" / "leak.tex").write_text("worst & 00012 \\\\\n")
    (w / "notes.md").write_text("see BraTS-GLI-00999-000\n")
    found = chk.subject_problems("val", w)
    assert len(found) == 2
    assert "leak.tex: subject IDs ['00012']" in found[0]
    assert "notes.md: holds a BraTS case ID" in found[1]


# ---------- the seal (AC-14) ----------

PROTOCOL_HASH = "48925eb52e0cbc05ee97ec1715484ad3cff7fc9573d8f3a68d6bf64abfe6745c"


# covers: AC-14
def test_the_seal_holds():
    from common.evaluation import protocol_hash
    assert protocol_hash() == PROTOCOL_HASH


# covers: AC-14. The scripts import only the standard library, third party packages and common/.
# No script name of any experiment folder, this one included, is imported by name: other folders
# have a make_table.py too, so a bare import could load theirs. Siblings load by file path.
def test_imports_stay_in_common_and_this_folder():
    others = {p.stem for p in (REPO / "experiments").glob("0*/*.py")}
    for path in sorted(EXP.glob("*.py")):
        for node in ast.walk(ast.parse(path.read_text())):
            if isinstance(node, ast.Import):
                names = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.module:
                names = [node.module]
            else:
                continue
            for name in names:
                assert name.split(".")[0] not in others, f"{path.name} imports {name}"


# ---------- hardening: the freeze guard and the formatters ----------

# covers: AC-4, AC-5. A run with --out never writes cutpoints.json, even when none exists. The
# check's scratch rerun takes this path, so writing here would break the freeze.
def test_a_val_run_with_out_never_writes_the_cut_points(toy, tmp_path):
    out = tmp_path / "scratch"
    assert ea.main(["--fold", "val", "--out", str(out)]) == 0
    assert not toy.cut.exists()
    assert json.loads((out / "run.json").read_text())["cutpoints_sha256"] is None


# covers: AC-4. A corrupt cutpoints.json is refused on val and left byte unchanged
def test_corrupt_cut_points_are_refused_on_val(toy, capsys):
    toy.cut.write_text("{not json")
    refused(capsys, ["--fold", "val"], "is not valid JSON", toy)
    assert toy.cut.read_text() == "{not json"


# covers: AC-5. A committed but corrupt cutpoints.json is refused before any test eval is read
def test_committed_corrupt_cut_points_are_refused_on_test(frozen, capsys):
    frozen.cut.write_text("{not json")
    commit_cut(frozen, "corrupt")
    refused_on_test(capsys, frozen, "is not valid JSON")


# covers: AC-17. bool is checked before int, so True stays True and never becomes 1
@pytest.mark.parametrize(("value", "text"), [
    (None, ""),
    (float("nan"), ""),
    (np.float32("nan"), ""),
    (True, "True"),
    (np.bool_(False), "False"),
    (7, "7"),
    (np.int64(228), "228"),
    (0.5, "0.500000"),
    (np.float32(0.25), "0.250000"),
    (1 / 3, "0.333333"),
    ("00012", "00012"),
])
def test_cell_formats_every_kind_of_value(value, text):
    assert ea.cell(value) == text


# covers: AC-16. Each LaTeX special character is escaped once; the braces it adds stay as they are
def test_tex_escapes_every_special_character_once():
    assert mt.tex("p < 0.05 & 95% CI") == r"p < 0.05 \& 95\% CI"
    assert mt.tex("\\") == r"\textbackslash{}"
    assert mt.tex("$#_{}~^") == r"\$\#\_\{\}\textasciitilde{}\textasciicircum{}"
    assert mt.tex("E3b-E3") == "E3b-E3"
    assert mt.tex(42) == "42"


# covers: AC-16. A difference cell: dashes when there is no difference, signed at 3 places
@pytest.mark.parametrize(("row", "text"), [
    ({"mean_diff": "", "ci_low": "", "ci_high": ""}, "--"),
    ({"mean_diff": "0.0", "ci_low": "", "ci_high": ""}, "+0.000"),
    ({"mean_diff": "-0.0625", "ci_low": "-0.125", "ci_high": "0.0005"},
     "-0.062 [-0.125, +0.001]"),
])
def test_diff_cell(row, text):
    assert mt.diff_cell(row) == text


# covers: AC-12. The claim map row count names every allowed count when it is wrong
def test_read_rows_names_the_allowed_counts(tmp_path):
    path = tmp_path / "claim_map.csv"
    path.write_text("line\nH1 WT\n")
    with pytest.raises(SystemExit, match="1 rows in claim_map.csv, expected 18 or 24"):
        mt.read_rows(path, mt.CLAIM_ROWS)
    assert mt.read_rows(path, 1) == [{"line": "H1 WT"}]
    with pytest.raises(SystemExit, match="missing"):
        mt.read_rows(tmp_path / "absent.csv")


# ---------- review fixes (docs/reviews/2026-12-03-exp-error-analysis.md) ----------

# covers: AC-4. A val run that fails after the inputs pass leaves no cutpoints.json behind
def test_a_failed_val_run_writes_no_cut_points(toy, monkeypatch):
    monkeypatch.setattr(ea, "empty_truth_rows", lambda cases, names: [])
    with pytest.raises(RuntimeError, match="AC-6"):
        ea.main(["--fold", "val"])
    assert json.loads((toy.out / "run.json").read_text())["status"] == "failed"
    assert not toy.cut.exists()


# covers: AC-1. A NaN true_ml is refused, never binned as large
def test_nan_true_ml_is_refused(toy, capsys):
    toy.edit("e1_seed43", lambda df: df.assign(true_ml=df["true_ml"].where(df.index != 3)))
    refused(capsys, ["--fold", "val"], "NaN true_ml", toy)


# covers: AC-2. gt_empty and true_ml must agree: empty truth has 0 ml, a tumour has more than 0
@pytest.mark.parametrize(("fn", "words"), [
    (lambda df: df.assign(true_ml=df["true_ml"].mask(df["gt_empty"], 0.5)),
     "empty truth with true_ml above 0"),
    (lambda df: df.assign(true_ml=df["true_ml"].mask(df["subject"] == "00012", 0.0)),
     "a tumour with true_ml of 0 or less"),
])
def test_true_ml_disagreeing_with_gt_empty_is_refused(toy, capsys, fn, words):
    for key in ea.RUN_IDS:
        toy.edit(key, fn)
    refused(capsys, ["--fold", "val"], words, toy)
