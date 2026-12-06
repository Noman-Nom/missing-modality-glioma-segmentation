"""Spec 0009, build step 5: open_test.py (AC-11, AC-12, AC-23, AC-25), on toy run, eval and record
folders. Every refusal is checked to read nothing: the case list, the cache, the weights and the
sweep are tripwires. Nothing here scores a model, and no number here is a result."""
import csv
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import pytest
from common.data import REGIONS
from common.evaluation import METRIC_COLUMNS, SEALED_FILES
from common.missing import PATTERNS

REPO = Path(__file__).resolve().parents[1]
E10 = REPO / "experiments" / "0010-complete-cost"


def load(path, name):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ot = load(E10 / "open_test.py", "cot_open_test")

COMMIT = "c0ffee"
RID = "e9-42"
RUN_REL = f"results/0010-complete-cost/runs/{RID}"
PINS = {"source_best_iteration": 8000, "source_best_sha256": "best", "splits_sha256": "splits"}
CASES = [f"BraTS-GLI-004{i:02d}-000" for i in range(3)]


class Read(Exception):
    """A tripwire: something was read that the gate must keep closed."""


def write_metrics(path, change=None):
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=METRIC_COLUMNS, lineterminator="\n")
        w.writeheader()
        for i, c in enumerate(CASES):
            for p in PATTERNS:
                for g in REGIONS:
                    row = {"eval_id": "x", "case": c, "subject": c.split("-")[2], "pattern_id": p,
                           "pattern_name": PATTERNS[p].name, "region": g, "dice": 0.5 + i / 10,
                           "hd95_mm": 5.0 + p / 10, "sensitivity": 0.5, "precision": 0.5,
                           "gt_empty": False, "pred_empty": False, "pred_ml": 20.0,
                           "true_ml": 20.0}
                    if change:
                        row = change(c, p, g, row)
                    w.writerow(row)


class Gate:
    """A tmp root that passes every gate rule: an E9 seed 42 run in runs.toml, its val eval in the
    0010 evals folder, the val compare record and the preflight record."""

    def __init__(self, root):
        self.root = root
        self.run = root / RUN_REL
        self.runs = root / "runs.toml"
        self.evals = root / ot.EVALS
        self.val = self.evals / f"{RID}-val"
        self.compare_val = root / ot.COMPARE_VAL
        self.run.mkdir(parents=True)
        (self.run / "run.json").write_text(json.dumps(
            {"run_id": RID, "status": "ok", "quick": False, "seed": 42, "config_hash": "rc"}))
        (self.run / "checkpoints").mkdir()
        (self.run / "checkpoints" / "best.pt").write_bytes(b"weights")
        self.runs.write_text(f'[e1]\nseed42 = "results/runs/e1-42"\n[e9]\nseed42 = "{RUN_REL}"\n')
        (root / "results/runs/e1-42").mkdir(parents=True)
        (root / "results/runs/e1-42/run.json").write_text(json.dumps(
            {"run_id": "e1-42", "status": "ok", "quick": False}))
        self.val.mkdir(parents=True)
        (self.val / "run.json").write_text(json.dumps(
            {"status": "ok", "gpu": None, "protocol_hash": "proto", "config_hash": "cfg", **PINS}))
        write_metrics(self.val / "metrics.csv")
        self.compare_val.mkdir(parents=True)
        self.set_compare()
        self.set_preflight()

    def set_compare(self, **changes):
        rec = {"status": "ok", "fold": "val", "git_dirty": False, "prereg_tag": "prereg-v2",
               "git_commit": COMMIT, "compare_hash_v2": "v2", "run_ids": {"e9_seed42": RID},
               "eval_sha256": {"e9_seed42": ot.sha256_file(self.val / "metrics.csv")}} | changes
        (self.compare_val / "run.json").write_text(json.dumps(rec))

    def set_preflight(self, **changes):
        rec = {"status": "ok", "git_commit": COMMIT, "date": "2026-12-06"} | changes
        (self.compare_val / ot.PREFLIGHT_V2).write_text(json.dumps(rec))

    def argv(self, *extra, run=None, fold="test"):
        base = ["--run", str(run or self.run), "--fold", fold, "--root", str(self.root),
                "--runs", str(self.runs), "--device", "cpu"]
        return base + (["--open-test"] if fold == "test" else []) + list(extra)


@pytest.fixture
def gate(tmp_path, monkeypatch):
    g = Gate(tmp_path)
    monkeypatch.setattr(ot, "git_info", lambda: (COMMIT, False))
    monkeypatch.setattr(ot, "descends_from_tag", lambda *a: True)
    monkeypatch.setattr(ot, "seal_problems", lambda c: [])
    monkeypatch.setattr(ot, "v2_seal_problems", lambda c, repo=None: [])
    monkeypatch.setattr(ot, "check_rules", lambda d, r: [])
    monkeypatch.setattr(ot, "source_pins", lambda d, r: dict(PINS))
    monkeypatch.setattr(ot, "protocol_hash", lambda: "proto")
    monkeypatch.setattr(ot, "eval_config", lambda: ({"eval": {"seed": 7, "quick": False}}, "cfg"))
    monkeypatch.setattr(ot, "compare_hash_v2", lambda repo=None: "v2")
    for name in ("eval_cases", "check_cache", "sweep", "build_model"):
        monkeypatch.setattr(ot, name, lambda *a, n=name, **k: (_ for _ in ()).throw(Read(n)))
    monkeypatch.setattr(ot.torch, "load", lambda *a, **k: (_ for _ in ()).throw(Read("load")))
    return g


# --- the seal (AC-11, AC-12) ----------------------------------------------------------------------

# covers: AC-12, the v2 seal is exactly the 11 files of the amended spec, in order
def test_sealed_v2_is_the_pinned_tuple():
    h = "experiments/0010-complete-cost"
    assert ot.SEALED_V2 == (
        f"{h}/hooks.py", f"{h}/train.py", f"{h}/select.py", f"{h}/compare_v2.py",
        f"{h}/open_test.py", "experiments/common/training.py", f"{h}/check_complete_cost.py",
        "experiments/0003-baseline/check_baseline.py", "experiments/0005-strategies/e3.toml",
        "experiments/0003-baseline/config.toml", f"{h}/selection.json")


def copy_sealed(root):
    for name in (*SEALED_FILES, *ot.SEALED_V2):
        dest = root / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        if (REPO / name).is_file():
            shutil.copyfile(REPO / name, dest)
        else:  # selection.json before the pilot
            dest.write_text('{"chosen": "e9"}\n')


# covers: AC-12, each entry the amendment added moves compare_hash_v2
@pytest.mark.parametrize("name", ot.SEALED_V2[-5:])
def test_compare_hash_v2_moves_with_each_added_file(tmp_path, name):
    copy_sealed(tmp_path)
    before = ot.compare_hash_v2(tmp_path)
    with open(tmp_path / name, "a") as f:
        f.write("\n")
    assert ot.compare_hash_v2(tmp_path) != before


# covers: AC-12, no selection.json is a listed error, never a traceback
def test_a_missing_sealed_file_is_a_listed_error(tmp_path):
    copy_sealed(tmp_path)
    (tmp_path / ot.SEALED_V2[-1]).unlink()
    value, errors = ot.hash_v2_or_error(tmp_path)
    assert value is None and "selection.json missing" in errors[0]


def git(repo, *args):
    return subprocess.run(["git", "-C", str(repo), *args], check=True, capture_output=True,
                          text=True).stdout.strip()


# covers: AC-23, the v2 seal is asked of git: a missing tag and a moved file read differently
def test_v2_seal_problems_on_a_tagged_repo(tmp_path):
    for name in ot.SEALED_V2:
        (tmp_path / name).parent.mkdir(parents=True, exist_ok=True)
        (tmp_path / name).write_text(name)
    git(tmp_path, "init", "-q")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "add", ".")
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qm", "a")
    first = git(tmp_path, "rev-parse", "HEAD")
    assert "is the tag missing" in ot.v2_seal_problems(first, tmp_path)[0]
    git(tmp_path, "tag", "prereg-v2")
    assert ot.v2_seal_problems(first, tmp_path) == []
    (tmp_path / ot.SEALED_V2[-1]).write_text('{"chosen": "e8"}')
    git(tmp_path, "-c", "user.name=t", "-c", "user.email=t@t", "commit", "-qam", "b")
    second = git(tmp_path, "rev-parse", "HEAD")
    assert "a v2 sealed file differs" in ot.v2_seal_problems(second, tmp_path)[0]


# covers: AC-11, no prereg-v1 sealed file differs in this checkout (skipped without the tag)
def test_no_prereg_v1_sealed_file_moved():
    tag = subprocess.run(["git", "-C", str(REPO), "rev-parse", "--verify", "-q",
                          "refs/tags/prereg-v1"], capture_output=True, check=False)
    if tag.returncode:
        pytest.skip("prereg-v1 is not in this checkout (a shallow CI clone has no tags)")
    diff = subprocess.run(["git", "-C", str(REPO), "diff", "--quiet", "refs/tags/prereg-v1",
                           "HEAD", "--", *SEALED_FILES], check=False)
    assert diff.returncode == 0


# --- the gate (AC-23) -----------------------------------------------------------------------------

def gate_errors(g, rec=None, git=(COMMIT, False)):
    rec = rec or json.loads((g.run / "run.json").read_text())
    return ot.gate_problems(rec, g.run, git, g.val, "proto", "cfg", root=g.root, runs=g.runs,
                            compare_val=g.compare_val, out=g.evals)


# covers: AC-23, a toy world that holds every rule opens the gate, and only then is anything read
def test_the_gate_opens_and_only_then_scoring_starts(gate):
    assert gate_errors(gate) == []
    assert ot.site_problems(gate.val, COMMIT, None, gate.compare_val) == []
    with pytest.raises(Read):
        ot.main(gate.argv())


def finish_test(g):
    d = g.evals / f"{RID}-test"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"status": "ok"}))


def write_running_test(g):
    d = g.evals / f"{RID}-test"
    d.mkdir()
    (d / "run.json").write_text(json.dumps({"status": "running"}))


REFUSALS = {
    "no --open-test": (lambda g, m: None, ["--run", "R"], "--open-test not given"),
    "rerun reason": (lambda g, m: None, ["--rerun-reason", "x"], "not allowed on test"),
    "proof on test": (lambda g, m: None, ["--proof"], "--proof is only for --fold val"),
    "dirty tree": (lambda g, m: m.setattr(ot, "git_info", lambda: (COMMIT, True)), [],
                   "commit first"),
    "before the tag": (lambda g, m: m.setattr(ot, "descends_from_tag", lambda *a: False), [],
                       "does not descend from prereg-v2"),
    "v1 seal moved": (lambda g, m: m.setattr(ot, "seal_problems", lambda c: ["v1 moved"]), [],
                      "v1 moved"),
    "v2 seal moved": (lambda g, m: m.setattr(ot, "v2_seal_problems",
                                             lambda c, repo=None: ["v2 moved"]), [], "v2 moved"),
    "comparator run": (lambda g, m: None, ["--run", "COMPARATOR"], "never opened here"),
    "not a slot": (lambda g, m: g.runs.write_text("[e9]\nseed42 = \"elsewhere\"\n"), [],
                   "not a slot path of a new arm"),
    "no val compare": (lambda g, m: (g.compare_val / "run.json").unlink(),
                       [], "run compare_v2.py --fold val first"),
    "val compare dirty": (lambda g, m: g.set_compare(git_dirty=True), [], "git_dirty is True"),
    "val compare other tag": (lambda g, m: g.set_compare(prereg_tag="prereg-v1"), [],
                              "prereg_tag is 'prereg-v1'"),
    "run not listed": (lambda g, m: g.set_compare(run_ids={"e9_seed42": "other"}), [],
                       "does not list run"),
    "val metrics changed": (lambda g, m: write_metrics(g.val / "metrics.csv", lambda c, p, r, row:
                                                       row | {"dice": 0.1}), [],
                            "changed since the val compare"),
    "v2 hash moved": (lambda g, m: m.setattr(ot, "compare_hash_v2", lambda repo=None: "moved"),
                      [], "a v2 sealed file moved"),
    "no selection.json": (lambda g, m: m.setattr(ot, "compare_hash_v2", lambda repo=None: (
        _ for _ in ()).throw(FileNotFoundError(2, "no", "selection.json"))), [],
        "selection.json missing"),
    "no preflight": (lambda g, m: (g.compare_val / ot.PREFLIGHT_V2).unlink(), [],
                     "the preflight has not passed"),
    "other preflight commit": (lambda g, m: g.set_preflight(git_commit="beef"), [],
                               "preflight passed on beef"),
    "other gpu": (lambda g, m: (g.val / "run.json").write_text(json.dumps(
        json.loads((g.val / "run.json").read_text()) | {"gpu": "Tesla T4"})), [],
        "run it in a T4 session"),
    "finished look": (lambda g, m: finish_test(g), [], "the one look at this run has happened"),
    "val eval rules": (lambda g, m: m.setattr(ot, "check_rules", lambda d, r: ["bad tie out"]),
                       [], "val eval: bad tie out"),
    "config differs": (lambda g, m: m.setattr(ot, "eval_config", lambda: ({}, "other")), [],
                       "config_hash differs"),
    "pins differ": (lambda g, m: m.setattr(ot, "source_pins", lambda d, r: PINS | {
        "source_best_sha256": "new"}), [], "source_best_sha256 differs"),
    "quick run": (lambda g, m: (g.run / "run.json").write_text(json.dumps(
        json.loads((g.run / "run.json").read_text()) | {"quick": True})), [], "a quick run"),
}


# covers: AC-23, each rule refuses with exit 2 under "test gate, nothing read", reading nothing
@pytest.mark.parametrize("name", REFUSALS)
def test_each_gate_rule_refuses_and_reads_nothing(gate, monkeypatch, capsys, name):
    breaks, extra, message = REFUSALS[name]
    breaks(gate, monkeypatch)
    argv = gate.argv()
    if extra[:1] == ["--run"]:
        if extra[1] == "COMPARATOR":
            argv[1] = str(gate.root / "results/runs/e1-42")
        else:
            argv.remove("--open-test")
    else:
        argv += extra
    assert ot.main(argv) == 2
    out = capsys.readouterr().out
    assert "test gate, nothing read" in out and message in out, out
    assert not (gate.evals / f"{RID}-test" / "metrics.csv").exists()


# covers: AC-23, an unfinished test folder is not a finished look, so it may resume
def test_an_unfinished_test_folder_does_not_close_the_gate(gate):
    write_running_test(gate)
    assert gate_errors(gate) == []


# --- modes and the proof (AC-25) -----------------------------------------------------------------

@pytest.mark.parametrize(("extra", "message"), [
    ([], "needs --out"),
    (["--out", "RESULTS"], "a proof goes to a scratch folder"),
    (["--out", "SCRATCH", "--open-test"], "--open-test is only for --fold test"),
])
def test_proof_mode_refusals(gate, capsys, extra, message):
    extra = [str(gate.root / "results/scratch") if e == "RESULTS" else
             str(gate.root.parent / "scratch") if e == "SCRATCH" else e for e in extra]
    assert ot.main(gate.argv("--proof", *extra, fold="val")) == 2
    assert message in capsys.readouterr().out


# covers: AC-25, a val eval of a new arm goes through evaluate.py, not here
def test_val_without_proof_is_refused(gate, capsys, tmp_path):
    assert ot.main(gate.argv("--out", str(tmp_path.parent / "s"), fold="val")) == 2
    assert "runs val only with --proof" in capsys.readouterr().out


def proof_pair(tmp_path, change=None):
    proof, ref = tmp_path / "proof", tmp_path / "ref"
    for d, c in ((proof, change), (ref, None)):
        d.mkdir()
        (d / "run.json").write_text(json.dumps({"status": "ok"}))
        write_metrics(d / "metrics.csv", c)
    return proof, ref


def at_first(column, value):
    return lambda c, p, g, row: row | ({column: value} if (c, p, g) == (CASES[0], 1, "WT")
                                       else {})


# covers: AC-25, the proof compares every row within the spec tolerances
@pytest.mark.parametrize(("change", "message"), [
    (None, None),
    (at_first("dice", 0.5 + 0.00005), None),
    (at_first("dice", 0.5 + 0.0002), "dice: 1 row(s)"),
    (at_first("hd95_mm", 5.1 + 0.02), "hd95_mm: 1 row(s)"),
    (at_first("pred_ml", 20.2), "pred_ml: 1 row(s)"),
    (at_first("hd95_mm", float("inf")), "hd95_mm: 1 row(s)"),
])
def test_proof_problems(tmp_path, change, message):
    errors = ot.proof_problems(*proof_pair(tmp_path, change))
    assert (errors == []) if message is None else message in errors[0]


def test_proof_needs_the_same_rows(tmp_path):
    proof, ref = proof_pair(tmp_path)
    write_metrics(proof / "metrics.csv", lambda c, p, g, row: row | {"case": "other"}
                  if c == CASES[0] else row)
    assert "row keys differ" in ot.proof_problems(proof, ref)[0]


def test_inf_matches_inf_in_the_proof(tmp_path):
    inf = at_first("hd95_mm", float("inf"))
    proof, ref = proof_pair(tmp_path, inf)
    write_metrics(ref / "metrics.csv", inf)
    assert ot.proof_problems(proof, ref) == []
