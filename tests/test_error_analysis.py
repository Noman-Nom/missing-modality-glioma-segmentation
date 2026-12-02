"""Spec 0007 error analysis, build step 1: toy truth on synthetic evals with a known answer.

The toy has 5 subjects. True volume per region is 1, 2, 3, 4 ml for the first four; the fifth has
5 ml in WT and TC and an empty ET. So ET has 4 non empty subjects with exact terciles 2 and 3, and
E1 seed averaged HD95 at pattern 1 of 10, 20, 30, 40 mm, whose linear P90 is 37.
"""
import csv
import hashlib
import importlib.util
import json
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


def eval_rows(eval_id, arm, seed):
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
                             "pred_ml": true_ml(s, region), "true_ml": true_ml(s, region)})
    return rows


def write_metrics(path, rows):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, METRIC_COLUMNS, lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


@pytest.fixture
def toy(tmp_path, monkeypatch):
    """A toy results tree for fold val; returns a helper with the paths and a rehash function."""
    conf = tmp_path / "results" / "0007-confirmation"
    compare = conf / "compare-val"
    compare.mkdir(parents=True)
    run_ids, hashes = {}, {}
    for arm in ea.ARMS:
        for seed in ea.SEEDS:
            key = f"{arm}_seed{seed}"
            rid = f"run-{key}"
            d = conf / "evals" / f"{rid}-val"
            d.mkdir(parents=True)
            write_metrics(d / "metrics.csv", eval_rows(f"{rid}-val", arm, seed))
            (d / "run.json").write_text(json.dumps({"status": "ok", "fold": "val"}))
            run_ids[key], hashes[key] = rid, sha(d / "metrics.csv")
    rec = {"compare_id": "compare-val", "status": "ok", "fold": "val", "n_cases": len(SUBJECTS),
           "run_ids": run_ids, "eval_sha256": hashes, "compare_hash": "c" * 64}
    (compare / "run.json").write_text(json.dumps(rec))
    monkeypatch.setattr(ea, "CONFIRMATION", conf)
    monkeypatch.setattr(ea, "RESULTS", tmp_path / "results" / "0008-error-analysis")
    monkeypatch.setattr(ea, "CUTPOINTS", tmp_path / "cutpoints.json")

    class Toy:
        root = tmp_path
        out = tmp_path / "results" / "0008-error-analysis" / "val"
        cut = tmp_path / "cutpoints.json"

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
    a, b = (tmp_path / x / "size_strata.csv" for x in "ab")
    assert a.read_bytes() == b.read_bytes()
    assert b"\r\n" not in a.read_bytes()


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


# covers: AC-5 (until build step 5). The test fold is refused outright
def test_test_fold_is_refused_for_now(toy, capsys):
    assert ea.main(["--fold", "test"]) == 1
    assert "AC-5 guard" in capsys.readouterr().out
    assert not (toy.out.parent / "test").exists()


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
    (other / "size_strata.csv").write_bytes((toy.out / "size_strata.csv").read_bytes())
    (other / "run.json").write_text(json.dumps(rec | {"git_commit": "0" * 40}))
    for name, folder in (("a", toy.out), ("b", other)):
        mt.main(["--fold", "val", "--run", str(folder), "--out-dir", str(tmp_path / name)])
    a, b = (tmp_path / x / "0008-error-analysis-val-size.tex" for x in "ab")
    assert a.read_bytes() == b.read_bytes()


# covers: AC-16
def test_size_table_refuses_an_unfinished_run(toy, tmp_path):
    toy.out.mkdir(parents=True)
    (toy.out / "run.json").write_text(json.dumps({"status": "failed", "fold": "val"}))
    with pytest.raises(SystemExit, match="expected 'ok'"):
        mt.main(["--fold", "val", "--run", str(toy.out), "--out-dir", str(tmp_path)])
