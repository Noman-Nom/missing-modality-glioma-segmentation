"""Spec 0009, build step 2: select.py (AC-8), check_complete_cost.py (AC-5, AC-6, AC-13) and the
E8 memory measure (AC-28)."""
import csv
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from common import evaluation
from common.runlog import dump_config, load_config
from conftest import only_run

REPO = Path(__file__).resolve().parents[1]
E1 = REPO / "experiments" / "0003-baseline"
E10 = REPO / "experiments" / "0010-complete-cost"


def load(folder, name):
    spec = importlib.util.spec_from_file_location(f"ccs_{folder.name[:4]}_{name}",
                                                  folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


sel, chk, mem = load(E10, "select"), load(E10, "check_complete_cost"), load(E10, "memory_test")
preprocess, baseline = load(E1, "preprocess"), load(E1, "train")


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], capture_output=True, text=True,
                          check=True).stdout.strip()


def init_repo(path):
    path.mkdir(parents=True, exist_ok=True)
    git(path, "init", "-q")
    git(path, "config", "user.email", "t@t")
    git(path, "config", "user.name", "t")
    git(path, "config", "commit.gpgsign", "false")
    return path


def commit_file(repo, rel, text):
    (repo / rel).parent.mkdir(parents=True, exist_ok=True)
    (repo / rel).write_text(text)
    git(repo, "add", rel)
    git(repo, "commit", "-q", "-m", rel)
    return git(repo, "rev-parse", "HEAD")


# --- the rule (AC-8) ----------------------------------------------------------------------------

def found(e3=(0.85, 0.74), **arms):
    """{arm: scores} with E3 and the three candidates; a candidate not given sits at E3."""
    out = {"e3": {"complete_tcet": e3[0], "incomplete": e3[1]}}
    for arm in ("e8", "e9", "e3x"):
        tcet, inc = arms.get(arm, e3)
        out[arm] = {"complete_tcet": tcet, "incomplete": inc}
    return out


# covers: AC-8, one eligible arm
def test_one_eligible_arm_is_chosen():
    assert sel.choose(found(e8=(0.86, 0.74))) == (["e8"], "e8")


# covers: AC-8, two arms in a tie: the cheaper one wins
def test_a_tie_goes_to_the_cheaper_arm():
    eligible, chosen = sel.choose(found(e8=(0.870, 0.74), e9=(0.870 - sel.TIE / 2, 0.74)))
    assert eligible == ["e9", "e8"] and chosen == "e9"


# covers: AC-8, outside the tie the highest score wins, whatever its cost
def test_outside_the_tie_the_highest_wins():
    eligible, chosen = sel.choose(found(e8=(0.870, 0.74), e3x=(0.870 - 2 * sel.TIE, 0.74)))
    assert eligible == ["e3x", "e8"] and chosen == "e8"


# covers: AC-8, none eligible: equal to E3 is not strictly above
def test_none_eligible_when_no_arm_beats_e3():
    assert sel.choose(found(e8=(0.85, 0.74), e9=(0.84, 0.80))) == ([], "none")


# covers: AC-8, below the incomplete floor: not eligible, though best on complete input
def test_an_arm_below_the_floor_is_not_eligible():
    floor = 0.74 - sel.FLOOR
    eligible, chosen = sel.choose(found(e8=(0.90, floor - 0.001), e9=(0.86, floor)))
    assert eligible == ["e9"] and chosen == "e9"


# covers: AC-8, the tie is measured from the best eligible arm, not from an ineligible one
def test_the_tie_ignores_an_ineligible_arm():
    eligible, chosen = sel.choose(found(e8=(0.95, 0.60), e9=(0.86, 0.74), e3x=(0.859, 0.74)))
    assert eligible == ["e3x", "e9"] and chosen == "e3x"


def rows_of(values, subjects=("00001", "00002")):
    """Toy metrics rows: values(subject, pattern, region) -> Dice, one case per subject."""
    return [{"case": f"BraTS-GLI-{s}-000", "subject": s, "pattern_id": str(p), "region": g,
             "dice": repr(values(s, p, g))}
            for s in subjects for p in range(1, 16) for g in ("WT", "TC", "ET")]


# covers: AC-8, the two scores on a toy case with a known answer, WT left out of complete_tcet
def test_scores_on_a_known_case():
    def values(s, p, g):
        if p == 1:
            return {"WT": 0.0, "TC": 1.0, "ET": 0.0}[g] if s == "00001" else 0.8
        return 0.2 if s == "00001" else 0.6
    tcet, incomplete = sel.scores(rows_of(values))
    assert tcet == pytest.approx((0.5 + 0.8) / 2, abs=1e-12)
    assert incomplete == pytest.approx((0.2 + 0.6) / 2, abs=1e-12)


# --- select.py on toy evals ---------------------------------------------------------------------

PILOT = {"e1": (0.88, 0.47), "e3": (0.85, 0.74), "e8": (0.86, 0.74), "e9": (0.861, 0.735),
         "e3x": (0.84, 0.75)}


def write_eval(folder, run_id, tcet, incomplete, eval_id=None, subjects=("00001", "00002")):
    folder.mkdir(parents=True)
    rows = rows_of(lambda s, p, g: tcet if p == 1 else incomplete, subjects)
    with open(folder / "metrics.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    (folder / "run.json").write_text(json.dumps({"eval_id": eval_id or f"{run_id}-val",
                                                 "fold": "val"}))


@pytest.fixture
def pilot(tmp_path, monkeypatch):
    """Five seed 42 runs, their val evals split across the two eval roots, check_rules and the
    commit check stubbed (each has its own test)."""
    roots = [tmp_path / "results/0010-complete-cost/evals", tmp_path / "results/0007/evals"]
    lines = []
    for arm, (tcet, inc) in PILOT.items():
        run = tmp_path / "results/runs" / f"run-{arm}"
        run.mkdir(parents=True)
        (run / "run.json").write_text(json.dumps({"run_id": run.name}))
        root = roots[1] if arm in ("e1", "e3") else roots[0]
        write_eval(root / f"{run.name}-val", run.name, tcet, inc)
        lines.append(f'[{arm}]\nseed42 = "results/runs/run-{arm}"\n')
    manifest = tmp_path / "runs.toml"
    manifest.write_text("\n".join(lines))
    calls = []
    monkeypatch.setattr(sel, "check_rules", lambda e, r: calls.append(Path(e).name) or [])
    monkeypatch.setattr(sel, "code_commit", lambda: ("c0ffee", []))
    out = tmp_path / "selection.json"
    argv = ["--runs", str(manifest), "--root", str(tmp_path), "--out", str(out),
            "--evals", *map(str, roots)]
    return type("P", (), {"argv": argv, "out": out, "roots": roots, "calls": calls,
                          "tmp": tmp_path})


# covers: AC-8, the file holds every field, and a second run is byte identical
def test_selection_json_holds_every_field_and_is_byte_identical(pilot):
    assert sel.main(pilot.argv) == 0
    first = pilot.out.read_bytes()
    result = json.loads(first)
    assert set(result) == {"e1", "e3", "e8", "e9", "e3x", "eligible", "chosen", "code_commit"}
    for arm, (tcet, inc) in PILOT.items():
        assert set(result[arm]) == {"complete_tcet", "incomplete", "eval_id", "metrics_sha256"}
        assert result[arm]["complete_tcet"] == pytest.approx(tcet, abs=1e-12)
        assert result[arm]["incomplete"] == pytest.approx(inc, abs=1e-12)
    assert result["eligible"] == ["e9", "e8"] and result["chosen"] == "e9"
    assert result["code_commit"] == "c0ffee"
    assert sel.main(pilot.argv) == 0
    assert pilot.out.read_bytes() == first


# covers: AC-8, check_rules runs on all 5 evals before any score
def test_check_rules_runs_on_every_eval(pilot):
    assert sel.main(pilot.argv) == 0
    assert sorted(pilot.calls) == sorted(f"run-{arm}-val" for arm in PILOT)


# covers: AC-8, the 0010 evals are searched first, then the 0007 ones
def test_the_complete_cost_evals_come_first(pilot):
    write_eval(pilot.roots[1] / "run-e8-val", "run-e8", 0.10, 0.10, eval_id="old")
    assert sel.main(pilot.argv) == 0
    assert json.loads(pilot.out.read_text())["e8"]["eval_id"] == "run-e8-val"


def refused(pilot, capsys, text):
    assert sel.main(pilot.argv) == 2
    out = capsys.readouterr().out
    assert text in out and "nothing written" in out
    assert not pilot.out.exists()


# covers: AC-8, a failed check_rules on one eval stops the selection
def test_a_failed_check_rules_writes_nothing(pilot, monkeypatch, capsys):
    monkeypatch.setattr(sel, "check_rules", lambda e, r: ["broken"] if "e9" in str(e) else [])
    refused(pilot, capsys, "e9 run-e9-val: broken")


# covers: AC-8, the real check_rules refuses a toy eval that lacks its config
def test_the_real_check_rules_refuses_a_bare_eval(pilot, monkeypatch, capsys):
    for path in pilot.tmp.glob("results/**/*-val/run.json"):
        path.write_text(json.dumps({**json.loads(path.read_text()), "status": "ok",
                                    "quick": False}))
    monkeypatch.setattr(sel, "check_rules", evaluation.check_rules)
    refused(pilot, capsys, "config.toml missing")


# covers: AC-8, a missing pilot eval
def test_a_missing_eval_writes_nothing(pilot, capsys):
    shutil.rmtree(pilot.roots[0] / "run-e3x-val")
    refused(pilot, capsys, "e3x: no run-e3x-val eval")


# covers: AC-8, an empty pilot slot
def test_an_empty_slot_writes_nothing(pilot, capsys):
    manifest = Path(pilot.argv[1])
    manifest.write_text(manifest.read_text().replace('"results/runs/run-e8"', '""'))
    refused(pilot, capsys, "e8 seed42: no run")


# covers: AC-8, every eval must hold the same subjects
def test_a_different_case_set_writes_nothing(pilot, capsys):
    shutil.rmtree(pilot.roots[0] / "run-e8-val")
    write_eval(pilot.roots[0] / "run-e8-val", "run-e8", 0.9, 0.7, subjects=("00001", "00003"))
    refused(pilot, capsys, "e8: case set differs")


# covers: AC-8, an uncommitted rule opens no eval at all
def test_an_uncommitted_rule_reads_no_eval(pilot, monkeypatch, capsys):
    monkeypatch.setattr(sel, "code_commit", lambda: (None, ["uncommitted"]))
    refused(pilot, capsys, "uncommitted")
    assert pilot.calls == []


# covers: AC-8, code_commit is the last commit of select.py, refused while it has edits
def test_code_commit_names_the_last_commit_of_select(tmp_path):
    repo = init_repo(tmp_path / "repo")
    assert sel.code_commit(repo)[0] is None
    first = commit_file(repo, sel.SELECT_PATH, "rule\n")
    commit_file(repo, "other.txt", "x\n")
    assert sel.code_commit(repo) == (first, [])
    (repo / sel.SELECT_PATH).write_text("rule changed\n")
    commit, problems = sel.code_commit(repo)
    assert commit is None and "uncommitted" in problems[0]


# --- check_complete_cost.py (AC-5, AC-6, AC-13) --------------------------------------------------

def make_source(root, rel, run_id):
    run = root / rel
    (run / "checkpoints").mkdir(parents=True)
    (run / "run.json").write_text(json.dumps({"run_id": run_id}))
    (run / "checkpoints" / "best.pt").write_bytes(run_id.encode())
    return run


@pytest.fixture
def world(tmp_path, monkeypatch):
    """A confirmation manifest with E1 and E3 at seed 42, and one sound E9 seed 42 run."""
    root = tmp_path
    make_source(root, "results/src/e1-42", "e1-42")
    e3 = make_source(root, "results/src/e3-42", "e3-42")
    comparators = '[e1]\nseed42 = "results/src/e1-42"\n\n[e3]\nseed42 = "results/src/e3-42"\n'
    confirm = tmp_path / "confirm.toml"
    confirm.write_text(comparators)
    run = root / "results/0010-complete-cost/runs/e9-run"
    run.mkdir(parents=True)
    cfg = chk.expected_config("e9")
    cfg["seed"] = 42
    dump_config(cfg, run / "config.toml")
    rec = {"run_id": "e9-run", "status": "ok", "quick": False, "seed": 42, "iterations": 8000,
           "val_history": [{"iteration": 1000 * i} for i in range(1, 9)], "best_score": 0.70,
           "git_commit": "abc"}
    (run / "run.json").write_text(json.dumps(rec))
    (run / "metrics_val.csv").write_text("case,region,dice\n")
    source = {"arm": "e3", "role": "init", "run_id": "e3-42", "run_path": "results/src/e3-42",
              "best_sha256": chk.sha256_file(e3 / "checkpoints" / "best.pt")}
    (run / "source.json").write_text(json.dumps(source))
    manifest = tmp_path / "runs.toml"
    manifest.write_text(comparators + '\n[e9]\nseed42 = "results/0010-complete-cost/runs/e9-run"'
                        '\n\n[replaced]\n')
    monkeypatch.setattr(chk, "sealed_problems", lambda commit, repo=None: [])
    argv = ["--runs", str(manifest), "--root", str(root), "--confirm-runs", str(confirm)]
    return type("W", (), {"argv": argv, "run": run, "rec": rec, "manifest": manifest,
                          "e3": e3, "root": root})


# covers: AC-5, a sound run passes
def test_a_sound_run_passes(world, capsys):
    assert chk.main(world.argv) == 0
    assert "PASS: 1 run(s)" in capsys.readouterr().out


def set_rec(world, **changes):
    (world.run / "run.json").write_text(json.dumps({**world.rec, **changes}))


def set_cfg(world, section, **changes):
    cfg = load_config(world.run / "config.toml")
    cfg[section].update(changes)
    dump_config(cfg, world.run / "config.toml")


def remove(world, name):
    (world.run / name).unlink()


def add_to_manifest(world, text):
    world.manifest.write_text(world.manifest.read_text() + text)


BREAKS = {
    "status": (lambda w: set_rec(w, status="failed"), "status is 'failed'"),
    "quick": (lambda w: set_rec(w, quick=True), "a quick run"),
    "seed": (lambda w: set_rec(w, seed=43), "slot says 42"),
    "iterations": (lambda w: set_rec(w, iterations=7000), "7000 iterations"),
    "val points": (lambda w: set_rec(w, val_history=[{}] * 7), "7 val points"),
    "metrics_val": (lambda w: remove(w, "metrics_val.csv"), "metrics_val.csv missing"),
    "source.json": (lambda w: remove(w, "source.json"), "source.json missing"),
    "source arm": (lambda w: (w.run / "source.json").write_text(json.dumps(
        {**json.loads((w.run / "source.json").read_text()), "arm": "e1"})), "arm is 'e1'"),
    "best.pt moved": (lambda w: (w.e3 / "checkpoints/best.pt").write_bytes(b"other"),
                      "best_sha256 does not match"),
    "config": (lambda w: set_cfg(w, "train", lr=1e-3), "config differs"),
    "best score": (lambda w: set_rec(w, best_score=0.55), "below BEST_SCORE_MIN"),
    "comparator row": (lambda w: w.manifest.write_text(w.manifest.read_text().replace(
        "e1-42", "e1-43")), "[e1] differs"),
    "unknown table": (lambda w: add_to_manifest(w, "\n[e10]\nseed42 = \"\"\n"),
                      "unknown table [e10]"),
    "outside results": (lambda w: w.manifest.write_text(w.manifest.read_text().replace(
        '"results/0010-complete-cost/runs/e9-run"', '"elsewhere/e9-run"')), "not under results/"),
    "repeated id": (lambda w: w.manifest.write_text(w.manifest.read_text().replace(
        "[replaced]", '[e3x]\nseed42 = "results/0010-complete-cost/runs/e9-run"\n\n[replaced]')),
                    "is in 2 slots"),
    "replaced format": (lambda w: add_to_manifest(w, 'old-1 = "e9 seed42"\n'),
                        "old-1: write it as"),
    "replaced too often": (lambda w: add_to_manifest(w, "".join(
        f'old-{i} = "e9 seed42: crashed"\n' for i in range(3))), "3 repeats"),
}


# covers: AC-5, AC-6, AC-13: each broken rule fails with its own line
@pytest.mark.parametrize("name", BREAKS)
def test_each_broken_rule_fails(world, capsys, name):
    brk, text = BREAKS[name]
    brk(world)
    assert chk.main(world.argv) == 1
    assert text in capsys.readouterr().out


# covers: AC-5, an empty manifest has nothing to pass
def test_no_filled_new_slot_fails(world, capsys):
    world.manifest.write_text(world.manifest.read_text().replace(
        '"results/0010-complete-cost/runs/e9-run"', '""'))
    assert chk.main(world.argv) == 1
    out = capsys.readouterr().out
    assert "no filled slot" in out
    assert all(f"{arm} seed42: empty" in out for arm in ("e8", "e9", "e3x"))


# covers: AC-1, AC-5: the committed tomls are the AC-1 configs
@pytest.mark.parametrize("arm", ["e8", "e9", "e3x"])
def test_the_committed_configs_are_the_ac1_configs(arm):
    assert chk.config_problems(arm, load_config(E10 / f"{arm}.toml")) == []


# covers: AC-5, BEST_SCORE_MIN comes from check_baseline.py
def test_best_score_min_is_read_from_check_baseline():
    assert chk.best_score_min() == 0.60


# covers: AC-13, the real manifest copies the comparator rows of 0007-confirmation
def test_the_real_manifest_is_well_formed():
    errors, dirs = chk.manifest_problems(E10 / "runs.toml", REPO)
    assert errors == []
    assert {slot for slot in dirs if slot[0] in ("e1", "e3")} == {
        (arm, s) for arm in ("e1", "e3") for s in chk.SEEDS}


# covers: AC-5, AC-11: a run commit that moved a sealed file, or that git does not know, fails
def test_sealed_problems_on_a_tagged_repo(tmp_path):
    repo = init_repo(tmp_path / "repo")
    sealed = chk.SEALED_FILES[0]
    commit_file(repo, sealed, "sealed\n")
    git(repo, "tag", chk.PREREG_TAG)
    same = commit_file(repo, "experiments/0010-complete-cost/new.py", "x\n")
    assert chk.sealed_problems(same, repo) == []
    moved = commit_file(repo, sealed, "changed\n")
    assert chk.sealed_problems(moved, repo) != []
    assert chk.sealed_problems("0" * 40, repo) != []


# --- the E8 memory measure (AC-28) ---------------------------------------------------------------

# covers: AC-28, the measure binds the real teacher and records its numbers; a CPU run never passes
def test_the_e8_measure_runs_with_the_teacher_and_records(setup, tmp_path, monkeypatch):
    assert preprocess.main(setup.pre_argv) == 0
    assert baseline.main(setup.train_argv) == 0
    run = only_run(setup.out)
    manifest = tmp_path / "runs.toml"
    manifest.write_text(f'[e1]\nseed42 = "{run}"\n\n[e3]\nseed42 = "{run}"\n')
    monkeypatch.setattr(mem.cc, "CONFIRM_RUNS", manifest)
    calls = []
    real = mem.cc.distill_hook
    monkeypatch.setattr(mem.cc, "distill_hook",
                        lambda *a, **k: calls.append(k["alpha"]) or real(*a, **k))
    cfg = {**setup.cfg, "strategy": {"name": "dropout"},
           "distill": {"teacher": "e1", "alpha": 0.5}}
    cfg["memory_test"] = {**cfg["memory_test"], "steps": 3}
    path = tmp_path / "e8.toml"
    dump_config(cfg, path)
    out = tmp_path / "measure"
    assert mem.main(["--config", str(path), "--device", "cpu", "--out", str(out)]) == 1
    result = json.loads((out / "memory_test.json").read_text())
    assert set(result) == set(mem.KEYS)
    assert result["steps"] == 3 and calls == [0.5] * 3
    assert result["seconds_per_iteration"] > 0 and result["teacher_run_id"] == run.name
    assert result["measured"] is False and "no GPU" in result["failure"]


# covers: AC-28, the measure is for E8 only
def test_the_measure_refuses_a_config_without_a_teacher(capsys):
    assert mem.main(["--config", str(E10 / "e9.toml"), "--device", "cpu"]) == 2
    assert "for E8" in capsys.readouterr().out
