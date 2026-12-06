"""Spec 0009, build step 4: compare_v2.py (AC-9, AC-14 to AC-19, AC-29) and make_table.py (AC-20),
on toy run and eval folders with known answers. Nothing here trains or scores a model, and no
number here is a result."""
import csv
import importlib.util
import json
import re
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from common.data import REGIONS
from common.evaluation import METRIC_COLUMNS, protocol_hash
from common.missing import PATTERNS

REPO = Path(__file__).resolve().parents[1]
E10 = REPO / "experiments" / "0010-complete-cost"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


cv = load(E10 / "compare_v2.py", "ccmp_compare_v2")
mt = load(E10 / "make_table.py", "ccmp_make_table")
ot = load(E10 / "open_test.py", "ccmp_open_test")
cs = load(REPO / "experiments" / "0007-confirmation" / "compare_seeds.py", "ccmp_compare_seeds")

N = 12
CASES = [f"BraTS-GLI-004{i:02d}-000" for i in range(N)]
INDEX = {c: i for i, c in enumerate(CASES)}
SEEDS = (42, 43, 44)
COMMIT = "c0ffee"


def toy_dice(arm, seed):
    """A known Dice per (case, pattern). E3 loses about 0.02 to 0.03 at pattern 1 and gains 0.05
    elsewhere; E9 is E1 at pattern 1 within 0.002 and beats E3 elsewhere by a little; E3x is E3
    plus 0.01 at pattern 1; E8 is E9 plus 0.001. A seed step moves every arm alike."""
    def dice(c, p):
        i = INDEX[c]
        base = 0.6 + i / 100 - (p > 1) * 0.1 + (seed - 43) * 0.002
        e3 = base + (p > 1) * 0.05 - (p == 1) * (0.02 + 0.001 * i)
        x = base + (p > 1) * (0.05 + 0.0005 * i) + (p == 1) * (0.0003 * i - 0.0015)
        return {"e1": base, "e3": e3, "e3x": e3 + (p == 1) * 0.01, "e9": x,
                "e8": x + 0.001}[arm]
    return dice


def write_metrics(path, dice, cases=CASES):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_COLUMNS, lineterminator="\n")
        w.writeheader()
        for c in cases:
            for p in PATTERNS:
                for g in REGIONS:
                    w.writerow({"eval_id": "x", "case": c, "subject": c.split("-")[2],
                                "pattern_id": p, "pattern_name": PATTERNS[p].name, "region": g,
                                "dice": dice(c, p), "hd95_mm": 10.0 - INDEX[c] / 10 - p / 100,
                                "sensitivity": 0.5, "precision": 0.5, "gt_empty": False,
                                "pred_empty": False, "pred_ml": 20.0, "true_ml": 20.0})


def run_rel(arm, seed):
    folder = "runs" if arm in ("e1", "e3") else "0010-complete-cost/runs"
    return f"results/{folder}/{arm}-{seed}"


def manifest_text(arms):
    return "\n".join(f"[{arm}]\n" + "".join(f'seed{s} = "{run_rel(arm, s)}"\n' for s in SEEDS)
                     for arm in arms)


class World:
    def __init__(self, root, x):
        self.root, self.x = root, x
        self.evals = root / "results" / "0010-complete-cost" / "evals"
        self.out = root / "out"
        self.runs = root / "runs.toml"
        self.selection = root / "selection.json"

    def argv(self, fold="val", *extra):
        return ["--runs", str(self.runs), "--fold", fold, "--evals", str(self.evals),
                "--out", str(self.out), "--root", str(self.root), *extra]

    def eval_dir(self, arm, seed, fold="val"):
        base = (self.root / "results" / "0007-confirmation" / "evals"
                if arm in ("e1", "e3") else self.evals)
        return base / f"{arm}-{seed}-{fold}"

    def folder(self, fold="val"):
        return self.out / f"compare-{fold}"

    def set_eval(self, arm, seed, at="val", **changes):
        path = self.eval_dir(arm, seed, at) / "run.json"
        rec = json.loads(path.read_text()) | changes
        path.write_text(json.dumps(rec))


def build(root, x, arms, fold="val"):
    """Run and eval folders of every slot of arms, and the manifest and selection.json."""
    w = World(root, x)
    w.runs.write_text(manifest_text(arms) + "\n[replaced]\n")
    (root / "confirm.toml").write_text(manifest_text(("e1", "e3")))
    w.selection.write_text(json.dumps({"chosen": x}))
    for arm in arms:
        for s in SEEDS:
            run = root / run_rel(arm, s)
            run.mkdir(parents=True, exist_ok=True)
            (run / "run.json").write_text(json.dumps({"run_id": f"{arm}-{s}"}))
            add_eval(w, arm, s, fold)
    return w


def add_eval(w, arm, seed, fold):
    d = w.eval_dir(arm, seed, fold)
    d.mkdir(parents=True, exist_ok=True)
    (d / "config.toml").write_text("[eval]\nseed = 7\nbootstrap_resamples = 400\nalpha = 0.05\n")
    (d / "run.json").write_text(json.dumps({
        "fold": fold, "n_cases": N, "protocol_hash": cv.EXPECTED_PROTOCOL_HASH,
        "config_hash": "cfg", "splits_sha256": "splits", "gpu": "Tesla T4",
        "git_commit": COMMIT}))
    write_metrics(d / "metrics.csv", toy_dice(arm, seed))


def patch(monkeypatch, w):
    monkeypatch.setattr(cv, "SELECTION", w.selection)
    monkeypatch.setattr(cv.ccc, "CONFIRM_RUNS", w.root / "confirm.toml")
    monkeypatch.setattr(cv.ccc, "run_problems", lambda *a, **k: [])
    monkeypatch.setattr(cv, "check_rules", lambda d, r: [])
    monkeypatch.setattr(cv, "git_info", lambda: (COMMIT, False))
    monkeypatch.setattr(cv, "compare_hash_v2", lambda: "v2")
    monkeypatch.setattr(cv, "descends_from_tag", lambda *a: True)


@pytest.fixture
def world(tmp_path, monkeypatch):
    """X = E9, so E3x goes on too (AC-9). The pilot seed of E8 sits in the manifest as well."""
    w = build(tmp_path, "e9", ("e1", "e3", "e9", "e3x"))
    with open(w.runs, "a") as f:
        f.write(f'\n[e8]\nseed42 = "{run_rel("e8", 42)}"\n')
    (tmp_path / run_rel("e8", 42)).mkdir(parents=True)
    patch(monkeypatch, w)
    return w


def verdict(w, fold="val"):
    return (w.folder(fold) / "verdict.txt").read_text().splitlines()


def word(line):
    return line.split(": ", 1)[1].split(" (", 1)[0]


# covers: AC-15, AC-16, AC-19, the happy path with the known toy answers
def test_happy_path_gives_the_known_words(world):
    assert cv.main(world.argv()) == 0
    lines = verdict(world)
    assert [line.split(":")[0] for line in lines] == [
        f"{h} {g}" for h in ("H5", "H6", "H7", "H8") for g in REGIONS]
    assert {word(line) for line in lines[:3]} == {"equivalent"}
    assert {word(line) for line in lines[3:6]} == {"not worse"}
    assert {word(line) for line in lines[6:9]} == {"gain"}
    assert {word(line) for line in lines[9:]} == {"gain"}


# covers: AC-19, the line formats
def test_verdict_lines_follow_the_spec_templates(world):
    cv.main(world.argv())
    num = r"[+-]\d+\.\d{6}"
    forms = {
        "H5": rf"\(X-E1, arm=e9, mean_diff={num}, median_diff={num}, ci=\[{num}, {num}\], "
              r"min_margin=\d+\.\d{6}, seeds_agree=\d/3, seeds_within=\d/3, p_raw=\S+\)$",
        "H6": rf"\(X-E3, arm=e9, mean_diff={num}, ci90_low={num}, seeds_not_worse=\d/3, "
              r"p_raw=\S+\)$",
        "H7": rf"\(X-E3, arm=e9, mean_diff={num}, ci_low={num}, seeds_agree=\d/3, p_raw=\S+\)$",
        "H8": rf"\(E9-E3x, mean_diff={num}, ci=\[{num}, {num}\], seeds_agree=\d/3, "
              r"seeds_within=\d/3, p_raw=\S+\)$"}
    for line in verdict(world):
        assert re.search(forms[line[:2]], line), line


# covers: AC-19, two runs give byte identical CSVs and verdict
def test_two_runs_are_byte_identical(world):
    cv.main(world.argv())
    first = {n: (world.folder() / n).read_bytes()
             for n in ("summary.csv", "patterns.csv", "per_seed.csv", "verdict.txt")}
    assert cv.main(world.argv("val", "--rerun-reason", "same again")) == 0
    assert {n: (world.folder() / n).read_bytes() for n in first} == first
    rec = json.loads((world.folder() / "run.json").read_text())
    assert rec["rerun_reason"] == "same again" and rec["superseded"].startswith("compare-val.")


# covers: AC-19, run.json schema
def test_run_json_holds_the_schema(world):
    cv.main(world.argv())
    rec = json.loads((world.folder() / "run.json").read_text())
    assert tuple(rec) == cv.RUN_JSON_KEYS
    assert rec["arm"] == "e9" and rec["prereg_tag"] == "prereg-v2"
    assert rec["compare_hash_v2"] == "v2" and rec["git_dirty"] is False
    assert sorted(rec["run_ids"]) == sorted(f"{a}_seed{s}" for a in ("e1", "e3", "e9", "e3x")
                                            for s in SEEDS)


# covers: AC-9, AC-18, the row counts and the seeds 43 and 44 rows
def test_outputs_hold_the_expected_rows(world):
    cv.main(world.argv())
    summary = pd.read_csv(world.folder() / "summary.csv")
    assert list(summary.columns) == cv.SUMMARY_COLUMNS
    assert summary["family"].value_counts().to_dict() == {
        "H5": 3, "H6": 3, "H7": 3, "H8": 3, "descriptive": 6}
    assert set(summary["arm"]) == {"e9"}
    assert len(pd.read_csv(world.folder() / "patterns.csv")) == 2 * 3 * 15 * 2
    per_seed = pd.read_csv(world.folder() / "per_seed.csv", dtype={"seed": str})
    assert per_seed["seed"].value_counts().to_dict() == {
        s: 2 * 3 * 2 * 3 for s in ("42", "43", "44", "43+44")}


# covers: AC-9, the 43+44 rows average only seeds 43 and 44
def test_the_late_rows_average_seeds_43_and_44():
    frames = {(arm, s): pd.DataFrame([
        {"case": c, "region": g, "pattern_id": p, "hd95_mm": 0.0,
         "dice": {42: 9.0, 43: 1.0, 44: 3.0}[s] * (arm == "e9")}
        for c in CASES for p in PATTERNS for g in REGIONS])
        for arm in ("e1", "e3", "e9", "e3x") for s in SEEDS}
    for r in cv.late_rows(frames, "e9"):
        if (r["metric"], r["region"], r["comparison"]) == ("dice", "WT", "X-E1"):
            assert r["seed"] == "43+44" and r["mean_diff"] == pytest.approx(2.0)


# covers: AC-9, AC-16, H8 only when X is E9
def test_an_e8_pick_has_no_h8_and_no_control(tmp_path, monkeypatch):
    w = build(tmp_path, "e8", ("e1", "e3", "e8"))
    patch(monkeypatch, w)
    assert cv.main(w.argv()) == 0
    assert not [line for line in verdict(w) if line.startswith("H8")]
    assert len(pd.read_csv(w.folder() / "summary.csv")) == 15


# covers: AC-18, the router takes E1 at pattern 1 and E3 elsewhere
def test_the_router_takes_e1_at_pattern_1_and_e3_elsewhere(world):
    cv.main(world.argv())
    summary = pd.read_csv(world.folder() / "summary.csv")
    router = summary[summary["comparison"] == "X-router"].set_index(["region", "level"])
    pattern = pd.read_csv(world.folder() / "patterns.csv")
    for g in REGIONS:
        one = pattern[(pattern["metric"] == "dice") & (pattern["region"] == g)]
        e1_p1 = one[(one["pattern_id"] == 1) & (one["comparison"] == "X-E1")]["mean_second"].iloc[0]
        e3_rest = one[(one["pattern_id"] > 1) & (one["comparison"] == "X-E3")]["mean_second"]
        assert router.loc[(g, "complete"), "mean_second"] == pytest.approx(e1_p1, abs=1e-6)
        assert router.loc[(g, "incomplete"), "mean_second"] == pytest.approx(e3_rest.mean(),
                                                                             abs=1e-5)
        assert pd.isna(router.loc[(g, "complete"), "p_raw"])


# covers: AC-16, a passing averaged H5 with one seed outside the margin reads split
def test_one_seed_outside_the_margin_turns_equivalent_into_split():
    row = {"region": "TC", "mean_diff": 0.0, "median_diff": 0.0, "ci_low": -0.005,
           "ci_high": 0.005, "p_raw": 0.9}
    per_seed = [{"metric": "dice", "region": "TC", "level": "complete", "comparison": "X-E1",
                 "mean_diff": v} for v in (0.02, -0.001, -0.019)]
    assert word(cv.claim_line("H5", "X-E1", row, per_seed, "e9")) == "split"
    per_seed[0]["mean_diff"] = 0.001
    per_seed[2]["mean_diff"] = 0.0
    assert word(cv.claim_line("H5", "X-E1", row, per_seed, "e9")) == "equivalent"


@pytest.mark.parametrize(("low", "x_low", "seeds", "want"), [
    (-0.010, None, (0.01, 0.0, -0.01), "not worse"),
    (-0.020, None, (0.01, 0.0, -0.01), "not shown"),
    (-0.010, None, (0.01, 0.0, -0.016), "split"),
])
def test_h6_words(low, x_low, seeds, want):
    summary = [{"family": f, "region": g, "mean_diff": 0.001, "median_diff": 0.0,
                "ci_low": low if f == "H6" else 0.01, "ci_high": 0.02, "p_raw": 0.5}
               for f in ("H5", "H6", "H7") for g in REGIONS]
    per_seed = [{"metric": "dice", "region": g, "level": level, "comparison": c, "mean_diff": v}
                for g in REGIONS for level in ("complete", "incomplete") for c in ("X-E1", "X-E3")
                for v in (seeds if level == "incomplete" else (0.001, 0.002, 0.003))]
    lines = cv.verdict_lines(summary, per_seed, "e8")
    assert {word(line) for line in lines if line.startswith("H6")} == {want}


# covers: AC-15, AC-29, equal to the sealed compare for E3 minus E1 on a toy table
def test_e3_minus_e1_matches_compare_seeds():
    frames = {(arm, s): pd.DataFrame([
        {"case": c, "region": g, "pattern_id": p,
         "dice": toy_dice(arm, s)(c, p) + 0.0007 * INDEX[c] * (s - 42) * (arm == "e3"),
         "hd95_mm": 10.0 - INDEX[c] / 10} for c in CASES for p in PATTERNS for g in REGIONS])
        for arm in ("e1", "e3") for s in SEEDS}
    old_frames = frames | {("e4", s): frames["e3", s] for s in SEEDS} | {
        ("e3b", s): frames["e3", s] for s in SEEDS}
    idx = np.random.default_rng(3).integers(0, N, size=(500, N))
    old_means = cs.averaged(old_frames)
    old_summary = [r for g in REGIONS for r in cs.h3_rows(old_means, g, idx)]
    old_lines = [line for line in cs.h3_verdict(old_summary, cs.per_seed_rows(old_frames))
                 if line.startswith("H3a")]
    means = cv.averaged(frames)
    new_lines = cv.verdict_lines(cv.summary_rows(means, "e3", idx),
                                 cv.per_seed_rows(frames, "e3"), "e3")[:3]
    assert len(old_lines) == len(new_lines) == 3
    for old, new in zip(old_lines, new_lines, strict=True):
        assert word(old) == word(new)
        assert old.split("mean_diff=", 1)[1] == new.split("mean_diff=", 1)[1]
    old_seeds, new_seeds = cs.per_seed_rows(old_frames), cv.per_seed_rows(frames, "e3")
    for g in REGIONS:
        for level in ("complete", "incomplete"):
            for floor in (-0.015, 0.0, 0.01):
                assert (cv.seeds_above(new_seeds, g, "X-E1", level, floor)
                        == cs.seeds_above(old_seeds, g, "E3-E1", level, floor))


# covers: AC-29, the copied protocol hash is the sealed one and today's
def test_the_pinned_protocol_hash_is_the_seal():
    assert cv.EXPECTED_PROTOCOL_HASH == cs.EXPECTED_PROTOCOL_HASH == protocol_hash()


# covers: AC-12, compare_hash_v2 covers SEALED_FILES then SEALED_V2, in that order
def test_compare_hash_v2_moves_with_a_v2_file(tmp_path):
    for name in (*ot.SEALED_FILES, *ot.SEALED_V2):
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        if (REPO / name).is_file():
            shutil.copyfile(REPO / name, tmp_path / name)
        else:  # selection.json, committed only after the pilot
            (tmp_path / name).write_text('{"chosen": "e9"}\n')
    before = ot.compare_hash_v2(tmp_path)
    with open(tmp_path / ot.SEALED_V2[0], "a") as f:
        f.write("\n")
    assert ot.compare_hash_v2(tmp_path) != before
    assert "experiments/0010-complete-cost/compare_v2.py" in ot.SEALED_V2


# --- guards (AC-14) -------------------------------------------------------------------------------

def edit_manifest(w, old, new):
    w.runs.write_text(w.runs.read_text().replace(old, new))


def add_finished_val(w):
    w.folder().mkdir(parents=True)
    (w.folder() / "run.json").write_text(json.dumps({"status": "ok"}))


GUARDS = {
    "no selection": (lambda w: w.selection.unlink(), "missing: run select.py"),
    "selection none": (lambda w: w.selection.write_text('{"chosen": "none"}'), "says none"),
    "active slot empty": (lambda w: edit_manifest(w, f'"{run_rel("e3x", 44)}"', '""'),
                          "e3x seed44: empty"),
    "inactive arm went on": (
        lambda w: edit_manifest(w, f'seed42 = "{run_rel("e8", 42)}"',
                                f'seed42 = "{run_rel("e8", 42)}"\nseed43 = "results/x/e8-43"'),
        "e8 seed43: filled, but e8 did not go on"),
    "comparator differs": (lambda w: edit_manifest(w, run_rel("e1", 43), "results/runs/other"),
                           "[e1] differs"),
    "eval missing": (lambda w: shutil.rmtree(w.eval_dir("e9", 43)), "e9 seed43 eval"),
    "protocol hash": (lambda w: w.set_eval("e9", 44, protocol_hash="old"), "not the pinned one"),
    "gpu differs": (lambda w: w.set_eval("e3x", 42, gpu="P100"), "gpu differs"),
    "fold": (lambda w: w.set_eval("e1", 42, fold="test"), "fold is 'test'"),
    "case set": (lambda w: write_metrics(w.eval_dir("e9", 42) / "metrics.csv",
                                         toy_dice("e9", 42), CASES[:-1]), "case set differs"),
    "infinite": (lambda w: write_metrics(w.eval_dir("e9", 42) / "metrics.csv",
                                         lambda c, p: float("inf")), "infinite"),
    "opened": (lambda w: (w.evals / "e9-42-test").mkdir(), "the test was opened"),
    "finished folder": (add_finished_val, "give --rerun-reason"),
}


@pytest.mark.parametrize("name", GUARDS)
def test_each_guard_exits_2_and_writes_nothing(world, capsys, name):
    breaks, message = GUARDS[name]
    breaks(world)
    before = sorted(world.out.rglob("*")) if world.out.exists() else []
    assert cv.main(world.argv()) == 2
    out = capsys.readouterr().out
    assert message in out, out
    after = sorted(world.out.rglob("*")) if world.out.exists() else []
    assert after == before


def test_a_dirty_tree_is_refused_on_val(world, monkeypatch, capsys):
    monkeypatch.setattr(cv, "git_info", lambda: (COMMIT, True))
    assert cv.main(world.argv()) == 2
    assert "commit first" in capsys.readouterr().out
    assert not world.out.exists()


def test_check_rules_and_the_run_checks_run_on_every_slot(world, monkeypatch, capsys):
    seen, runs = [], []
    monkeypatch.setattr(cv, "check_rules", lambda d, r: seen.append(d.name) or ["bad tie out"])
    monkeypatch.setattr(cv.ccc, "run_problems", lambda arm, seed, *a: runs.append((arm, seed))
                        or [])
    assert cv.main(world.argv()) == 2
    assert len(seen) == 12 and "bad tie out" in capsys.readouterr().out
    assert sorted(runs) == sorted([("e8", 42), *((a, s) for a in ("e9", "e3x") for s in SEEDS)])


def test_a_failed_run_check_is_refused(world, monkeypatch, capsys):
    monkeypatch.setattr(cv.ccc, "run_problems", lambda arm, *a: ["status bad"] if arm == "e3x"
                        else [])
    assert cv.main(world.argv()) == 2
    assert "e3x seed42: status bad" in capsys.readouterr().out


@pytest.fixture
def test_world(world):
    """A finished val compare, the preflight record, and every test eval."""
    assert cv.main(world.argv()) == 0
    for arm in ("e1", "e3", "e9", "e3x"):
        for s in SEEDS:
            add_eval(world, arm, s, "test")
    (world.folder() / cv.PREFLIGHT_V2).write_text(json.dumps({"status": "ok",
                                                              "git_commit": COMMIT}))
    return world


def test_the_test_compare_runs_after_the_val_record(test_world):
    assert cv.main(test_world.argv("test")) == 0
    rec = json.loads((test_world.folder("test") / "run.json").read_text())
    assert rec["fold"] == "test" and len(verdict(test_world, "test")) == 12


TEST_GUARDS = {
    "no val record": (lambda w, m: shutil.rmtree(w.folder()), "run compare_v2.py --fold val"),
    "v2 seal moved": (lambda w, m: m.setattr(cv, "compare_hash_v2", lambda: "moved"),
                      "a v2 sealed file moved"),
    "no preflight": (lambda w, m: (w.folder() / cv.PREFLIGHT_V2).unlink(), "preflight did not"),
    "other commit": (lambda w, m: w.set_eval("e9", 43, "test", git_commit="beef"),
                     "is not the preflight's"),
    "before the tag": (lambda w, m: m.setattr(cv, "descends_from_tag", lambda *a: False),
                       "does not descend from prereg-v2"),
}


@pytest.mark.parametrize("name", TEST_GUARDS)
def test_each_test_guard_exits_2(test_world, monkeypatch, capsys, name):
    breaks, message = TEST_GUARDS[name]
    breaks(test_world, monkeypatch)
    assert cv.main(test_world.argv("test")) == 2
    assert message in capsys.readouterr().out
    assert not test_world.folder("test").exists()


def test_comparator_test_evals_need_no_v2_descent(test_world, monkeypatch):
    asked = []
    monkeypatch.setattr(cv, "descends_from_tag", lambda c, tag, r: asked.append(tag) or True)
    assert cv.main(test_world.argv("test")) == 0
    assert asked == ["prereg-v2"] * 6  # E9 and E3x only, never E1 or E3


# --- the preflight (AC-24) ------------------------------------------------------------------------

@pytest.fixture
def pre_world(world, monkeypatch):
    """A finished val compare, and every rule the preflight asks of open_test.py passing."""
    assert cv.main(world.argv()) == 0
    world.gated = []
    monkeypatch.setattr(cv.ot, "gate_problems",
                        lambda rec, *a, **k: world.gated.append(rec["run_id"]) or [])
    monkeypatch.setattr(cv.ot, "eval_config", lambda: ({}, "cfg"))
    monkeypatch.setattr(cv, "protocol_hash", lambda: cv.EXPECTED_PROTOCOL_HASH)
    monkeypatch.setattr(cv, "is_ancestor", lambda *a: True)
    return world


def preflight_record(w):
    return w.folder() / cv.PREFLIGHT_V2


# covers: AC-24, a passing preflight writes its record, and gates only the new arm runs
def test_the_preflight_passes_and_writes_its_record(pre_world):
    assert cv.main(pre_world.argv("test", "--preflight")) == 0
    rec = json.loads(preflight_record(pre_world).read_text())
    assert rec["status"] == "ok" and rec["git_commit"] == COMMIT and rec["date"]
    assert sorted(pre_world.gated) == sorted(f"{a}-{s}" for a in ("e9", "e3x") for s in SEEDS)
    assert not pre_world.folder("test").exists()


PREFLIGHT_GUARDS = {
    "gate": (lambda w, m: m.setattr(cv.ot, "gate_problems", lambda *a, **k: ["v2 moved"]),
             "gate: v2 moved"),
    "protocol": (lambda w, m: m.setattr(cv, "protocol_hash", lambda: "other"),
                 "protocol_hash() is not the pinned one"),
    "squash": (lambda w, m: m.setattr(cv, "is_ancestor", lambda *a: False), "never a squash"),
    "no val record": (lambda w, m: (w.folder() / "run.json").unlink(),
                      "run compare_v2.py --fold val first"),
    "other arm": (lambda w, m: w.selection.write_text('{"chosen": "e8"}'), "e8"),
    "val eval moved": (lambda w, m: w.set_eval("e9", 43, splits_sha256="other"),
                       "splits_sha256"),
}


# covers: AC-24, a refused preflight exits 2 and deletes an older record
@pytest.mark.parametrize("name", PREFLIGHT_GUARDS)
def test_a_refused_preflight_deletes_the_old_record(pre_world, monkeypatch, capsys, name):
    assert cv.main(pre_world.argv("test", "--preflight")) == 0
    breaks, message = PREFLIGHT_GUARDS[name]
    breaks(pre_world, monkeypatch)
    assert cv.main(pre_world.argv("test", "--preflight")) == 2
    assert message in capsys.readouterr().out
    assert not preflight_record(pre_world).exists()


# covers: AC-24, once a new arm test eval exists the record stays exactly as it is
def test_after_the_look_a_refused_preflight_keeps_the_record(pre_world, monkeypatch, capsys):
    assert cv.main(pre_world.argv("test", "--preflight")) == 0
    before = preflight_record(pre_world).read_bytes()
    (pre_world.evals / "e9-42-test").mkdir()
    assert cv.main(pre_world.argv("test", "--preflight")) == 2
    assert "the test was opened already" in capsys.readouterr().out
    assert preflight_record(pre_world).read_bytes() == before


def test_the_preflight_is_only_for_test(pre_world, capsys):
    assert cv.main(pre_world.argv("val", "--preflight")) == 2
    assert "--preflight is only for --fold test" in capsys.readouterr().out


# --- make_table.py (AC-20) --------------------------------------------------------------------------

def test_make_table_writes_four_tables_with_the_caption_start(world, tmp_path):
    cv.main(world.argv())
    out = tmp_path / "tables"
    assert mt.main(["--compare", str(world.folder()), "--out-dir", str(out)]) == 0
    names = sorted(p.name for p in out.iterdir())
    assert names == [f"0010-complete-cost-val-{n}.tex"
                     for n in ("patterns", "router", "seeds", "summary")]
    for p in out.iterdir():
        text = p.read_text()
        assert "\\caption{Development fold, not a test result." in text
        assert "n = 12, seeds 42, 43 and 44." in text
        assert "tab:complete-cost-val-" in text
    summary = (out / "0010-complete-cost-val-summary.tex").read_text()
    assert summary.count(" equivalent \\\\") == 3 and "H8 & E9-E3x" in summary
    assert "43+44" in (out / "0010-complete-cost-val-seeds.tex").read_text()


def test_make_table_takes_words_from_verdict(world, tmp_path):
    cv.main(world.argv())
    path = world.folder() / "verdict.txt"
    path.write_text(path.read_text().replace("H5 WT: equivalent", "H5 WT: inconclusive"))
    out = tmp_path / "tables"
    mt.main(["--compare", str(world.folder()), "--out-dir", str(out)])
    assert "H5 & E9-E1 & WT & Complete" in (out / "0010-complete-cost-val-summary.tex").read_text()
    assert " inconclusive \\\\" in (out / "0010-complete-cost-val-summary.tex").read_text()


def test_make_table_exits_1_and_writes_nothing_unless_ok(world, tmp_path):
    cv.main(world.argv())
    rec = json.loads((world.folder() / "run.json").read_text()) | {"status": "partial"}
    (world.folder() / "run.json").write_text(json.dumps(rec))
    out = tmp_path / "tables"
    with pytest.raises(SystemExit) as e:
        mt.main(["--compare", str(world.folder()), "--out-dir", str(out)])
    assert e.value.code != 0 and not out.exists()


def test_make_table_test_caption(test_world, tmp_path):
    cv.main(test_world.argv("test"))
    out = tmp_path / "tables"
    mt.main(["--compare", str(test_world.folder("test")), "--out-dir", str(out)])
    text = (out / "0010-complete-cost-test-router.tex").read_text()
    assert "\\caption{Test fold, second preregistered look (prereg-v2)." in text
