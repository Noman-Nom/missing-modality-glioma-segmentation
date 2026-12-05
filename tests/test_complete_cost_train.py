"""Spec 0009, build step 1: init_state, the distillation hook, the E8, E9 and E3x configs and
train.py with source.json (AC-1 to AC-4). Tiny synthetic CPU runs only, no real data."""
import csv
import importlib.util
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from common import training
from common.runlog import dump_config, load_config, load_run
from common.strategies import _drop, dropout_hook, keep_batch
from conftest import only_run

REPO = Path(__file__).resolve().parents[1]
E1 = REPO / "experiments" / "0003-baseline"
E5 = REPO / "experiments" / "0005-strategies"
E10 = REPO / "experiments" / "0010-complete-cost"


def load(folder, name):
    spec = importlib.util.spec_from_file_location(f"cc_{folder.name[:4]}_{name}",
                                                  folder / f"{name}.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


preprocess, baseline = load(E1, "preprocess"), load(E1, "train")
cc_train, cc_hooks = load(E10, "train"), load(E10, "hooks")


@pytest.fixture(autouse=True)
def restore_determinism():
    yield
    torch.use_deterministic_algorithms(False)


def losses(run):
    with open(run / "train_log.csv", newline="") as f:
        return [r["loss"] for r in csv.DictReader(f)]


def toy_batch(seed=0, n=3):
    g = torch.Generator().manual_seed(seed)
    return {"case": [f"c{i}" for i in range(n)],
            "image": torch.randn(n, 4, 8, 8, 8, generator=g),
            "label": (torch.rand(n, 3, 8, 8, 8, generator=g) > 0.5).float()}


def toy_teacher():
    torch.manual_seed(0)
    return torch.nn.Conv3d(4, 3, 1).requires_grad_(False)


# --- AC-2: the distillation hook ---------------------------------------------------------------

# covers: AC-2. Same rng state in, same ids, same dropped image, same rng state out, so E8 and E3
# stay on one draw stream for every later iteration too.
def test_distill_hook_draws_exactly_what_dropout_hook_draws():
    batch = toy_batch()
    r_distill, r_drop, r_ids = (np.random.default_rng(7) for _ in range(3))
    out = cc_hooks.distill_hook(batch, r_distill, teacher=toy_teacher(), alpha=0.5)
    ref = dropout_hook(batch, r_drop)
    _, ids = _drop(batch, r_ids)
    assert torch.equal(out["image"], ref["image"])
    assert r_distill.bit_generator.state == r_drop.bit_generator.state == r_ids.bit_generator.state
    assert len(ids) == 3 and not torch.equal(out["image"], batch["image"])


# covers: AC-2
def test_alpha_zero_gives_back_the_hard_label():
    batch = toy_batch()
    out = cc_hooks.distill_hook(batch, np.random.default_rng(1), teacher=toy_teacher(), alpha=0)
    assert torch.equal(out["label"], batch["label"])


# covers: AC-2. The teacher sees the complete image (not the dropped one) and gives no gradient.
def test_the_soft_label_mixes_label_and_teacher_on_the_complete_image():
    batch, teacher = toy_batch(), toy_teacher()
    out = cc_hooks.distill_hook(batch, np.random.default_rng(1), teacher=teacher, alpha=0.5)
    p = torch.sigmoid(teacher(batch["image"]))
    assert torch.allclose(out["label"], 0.5 * batch["label"] + 0.5 * p)
    assert not out["label"].requires_grad and not teacher.training
    assert out["case"] == batch["case"]


# --- AC-1: the configs ------------------------------------------------------------------------

def without(cfg, *sections):
    return {k: v for k, v in cfg.items() if k not in sections}


# covers: AC-1
def test_e8_is_e3_plus_distill_only():
    e8 = load_config(E10 / "e8.toml")
    assert e8["distill"] == {"teacher": "e1", "alpha": 0.5}
    assert without(e8, "distill") == load_config(E5 / "e3.toml")


# covers: AC-1
def test_e9_is_e1_with_the_four_train_changes_and_finetune():
    e1, e9 = load_config(E1 / "config.toml"), load_config(E10 / "e9.toml")
    assert e9["finetune"] == {"init": "e3"}
    changed = {"iterations": 8000, "val_every": 1000, "warmup": 200, "lr": 1e-4}
    assert {k: v for k, v in e9["train"].items() if e1["train"][k] != v} == changed
    e1["train"].update(changed)
    assert without(e9, "finetune") == e1


# covers: AC-1. E9 and E3x differ only in [strategy].
def test_e3x_is_e9_plus_dropout_only():
    e3x = load_config(E10 / "e3x.toml")
    assert e3x["strategy"] == {"name": "dropout"}
    assert without(e3x, "strategy") == load_config(E10 / "e9.toml")


# covers: AC-1, AC-4
@pytest.mark.parametrize("name, arm", [("e8", "e8"), ("e9", "e9"), ("e3x", "e3x")])
def test_the_real_configs_pass_every_check(name, arm):
    cfg = load_config(E10 / f"{name}.toml")
    assert cc_train.arm_of(cfg) == arm
    assert training.check_config(cfg) == [] and cc_train.arm_problems(cfg) == []


# covers: AC-4
def test_a_config_of_no_arm_or_both_is_refused():
    cfg = load_config(E1 / "config.toml")
    assert cc_train.arm_problems(cfg)
    assert cc_train.arm_problems({**cfg, "distill": {"teacher": "e1", "alpha": 0.5},
                                  "finetune": {"init": "e3"}})
    e8 = load_config(E10 / "e8.toml")
    assert cc_train.arm_problems({**e8, "distill": {"teacher": "e1", "alpha": 2}})
    assert cc_train.arm_problems(without(e8, "strategy"))


# --- tiny runs ----------------------------------------------------------------------------------

@pytest.fixture
def src(setup, tmp_path, monkeypatch):
    """A finished tiny E1 run at seed 42 as the e1 and e3 source of a tiny manifest, and a helper
    that writes a tiny arm config and gives its train.py argv."""
    assert preprocess.main(setup.pre_argv) == 0
    assert baseline.main(setup.train_argv) == 0
    run = only_run(setup.out)
    manifest = tmp_path / "runs.toml"
    manifest.write_text(f'[e1]\nseed42 = "{run}"\n\n[e3]\nseed42 = "{run}"\n')
    monkeypatch.setattr(cc_train, "CONFIRM_RUNS", manifest)
    out = tmp_path / "cc"

    def argv(arm, **train_settings):
        cfg = {k: v for k, v in setup.cfg.items() if k != "strategy"}
        cfg["train"] = {**cfg["train"], **train_settings}
        if arm == "e8":
            cfg.update(strategy={"name": "dropout"}, distill={"teacher": "e1", "alpha": 0.5})
        else:
            cfg["finetune"] = {"init": "e3"}
            if arm == "e3x":
                cfg["strategy"] = {"name": "dropout"}
        path = tmp_path / f"{arm}.toml"
        dump_config(cfg, path)
        return ["--config", str(path), "--out", str(out), "--device", "cpu"]

    class S:
        pass

    s = S()
    s.run, s.manifest, s.out, s.argv, s.setup = run, manifest, out, argv, setup
    return s


# covers: AC-3. The default path is unchanged: no keyword and init_state=None train alike.
def test_train_without_init_state_is_unchanged(setup, tmp_path):
    assert preprocess.main(setup.pre_argv) == 0
    runs = []
    for i, extra in enumerate([{}, {"init_state": None}]):
        d = tmp_path / f"r{i}"
        d.mkdir()
        assert training.train(setup.cfg, d, f"r{i}", setup.train, setup.val,
                              device=torch.device("cpu"), **extra) == 0
        runs.append(losses(d))
    assert runs[0] == runs[1]


# covers: AC-3. Given weights are loaded before the first step.
def test_init_state_sets_the_start_weights(src, tmp_path, monkeypatch):
    state = torch.load(src.run / "checkpoints" / "best.pt", map_location="cpu")["model"]
    seen = {}
    real = training.Trainer.step

    def spy(self, it, *a, **k):
        if it == 1:
            seen.update({k: v.clone() for k, v in self.model.state_dict().items()})
        return real(self, it, *a, **k)

    monkeypatch.setattr(training.Trainer, "step", spy)
    d = tmp_path / "init"
    d.mkdir()
    setup = src.setup
    assert training.train(setup.cfg, d, "init", setup.train, setup.val,
                          device=torch.device("cpu"), init_state=state) == 0
    assert all(torch.equal(seen[k], v) for k, v in state.items())


def fail_then_resume(src, arm, monkeypatch):
    """A tiny arm run that fails at iteration 3 (last.pt at 2), then a resume of it."""
    monkeypatch.setenv("BASELINE_INJECT_INF", "3")
    assert cc_train.main(src.argv(arm, iterations=4, val_every=2)) == 1
    monkeypatch.delenv("BASELINE_INJECT_INF")
    return only_run(src.out)


# covers: AC-3, AC-4. A resume ignores init_state (last.pt holds the full state), and an E8
# resume binds the distill hook again.
@pytest.mark.parametrize("arm", ["e8", "e9", "e3x"])
def test_a_resume_rebinds_the_arm_and_ignores_init_state(src, arm, monkeypatch):
    run = fail_then_resume(src, arm, monkeypatch)
    calls = []
    real = cc_train.train
    monkeypatch.setattr(cc_train, "train", lambda *a, **k: calls.append(k) or real(*a, **k))
    assert cc_train.main(["--resume", str(run), "--device", "cpu"]) == 0
    (k,) = calls
    assert k["resume"] is True and k.get("init_state") is None
    hook = k["batch_hook"]
    want = {"e8": "distill_hook", "e9": keep_batch.__name__, "e3x": dropout_hook.__name__}[arm]
    assert getattr(hook, "func", hook).__name__ == want
    assert load_run(run)["status"] == "ok"


# covers: AC-1, AC-4, AC-28 (quick part, on toy data). Each arm trains and writes source.json.
@pytest.mark.parametrize("arm, role, source", [("e8", "teacher", "e1"), ("e9", "init", "e3"),
                                               ("e3x", "init", "e3")])
def test_each_arm_trains_and_writes_source_json(src, arm, role, source):
    assert cc_train.main(src.argv(arm)) == 0
    run = only_run(src.out)
    assert load_run(run)["status"] == "ok"
    s = json.loads((run / "source.json").read_text())
    assert s == {"arm": source, "role": role, "run_id": load_run(src.run)["run_id"],
                 "run_path": str(src.run),
                 "best_sha256": cc_train.sha256_file(src.run / "checkpoints" / "best.pt")}
    assert cc_train.arm_of(load_config(run / "config.toml")) == arm


# covers: AC-2, AC-4. E8 is not a silent E3: same draws, a different label, different losses.
def test_e8_trains_differently_from_e3_at_the_same_seed(src):
    assert cc_train.main(src.argv("e8")) == 0
    e8 = losses(only_run(src.out))
    src.setup.cfg["strategy"] = {"name": "dropout"}
    dump_config(src.setup.cfg, src.setup.config)
    e3_out = src.setup.out.parent / "e3runs"
    assert baseline.main(["--config", str(src.setup.config), "--out", str(e3_out),
                          "--device", "cpu"]) == 0
    assert e8 != losses(only_run(e3_out))


# covers: AC-3, AC-4. E9 starts from the source weights, so it is not a fresh E1.
def test_e9_does_not_train_like_a_fresh_e1(src):
    assert cc_train.main(src.argv("e9")) == 0
    assert losses(only_run(src.out)) != losses(src.run)


# --- AC-4: provenance refusals -----------------------------------------------------------------

def edit_run_json(run, **changes):
    rec = json.loads((run / "run.json").read_text())
    rec.update(changes)
    (run / "run.json").write_text(json.dumps(rec))


# covers: AC-4
@pytest.mark.parametrize("change", [{"status": "failed"}, {"quick": True}, {"seed": 43}])
def test_a_bad_source_run_is_refused_before_training(src, change, capsys):
    edit_run_json(src.run, **change)
    assert cc_train.main(src.argv("e9")) == 2
    assert "source run refused" in capsys.readouterr().out
    assert not src.out.exists()


# covers: AC-4
def test_a_missing_slot_is_refused(src, capsys):
    assert cc_train.main(src.argv("e8") + ["--seed", "43"]) == 2
    assert "no e1 run for seed 43" in capsys.readouterr().out


# covers: AC-4
def test_a_missing_best_pt_is_refused(src, capsys):
    (src.run / "checkpoints" / "best.pt").rename(src.run / "best.bak")
    assert cc_train.main(src.argv("e3x")) == 2
    assert "no checkpoints/best.pt" in capsys.readouterr().out


# covers: AC-4, AC-5. A source whose best.pt changed since the run started is refused on resume.
def test_a_resume_with_a_changed_source_is_refused(src, monkeypatch, capsys):
    run = fail_then_resume(src, "e9", monkeypatch)
    s = json.loads((run / "source.json").read_text())
    s["best_sha256"] = "0" * 64
    (run / "source.json").write_text(json.dumps(s))
    assert cc_train.main(["--resume", str(run), "--device", "cpu"]) == 2
    assert "source.json best_sha256" in capsys.readouterr().out


# covers: AC-4
def test_a_resume_without_source_json_is_refused(src, monkeypatch, capsys):
    run = fail_then_resume(src, "e8", monkeypatch)
    (run / "source.json").unlink()
    assert cc_train.main(["--resume", str(run), "--device", "cpu"]) == 2
    assert "source.json is missing" in capsys.readouterr().out


# covers: AC-4. The real manifest names a finished run for every arm source at every seed.
def test_the_real_manifest_names_the_sources():
    import tomllib
    runs = tomllib.loads(cc_train.CONFIRM_RUNS.read_text())
    for arm in ("e1", "e3"):
        assert all(runs[arm][f"seed{s}"] for s in (42, 43, 44))


# covers: AC-5, AC-7. The unchanged E1 evaluate.py and the sealed E2 sweep accept a run folder
# whose config holds [distill] or [finetune] and which holds source.json.
@pytest.mark.parametrize("arm", ["e8", "e9"])
def test_the_unchanged_eval_scripts_accept_an_arm_run(src, arm, tmp_path):
    evaluate = load(E1, "evaluate")
    sweep = load(REPO / "experiments" / "0004-missing-eval", "evaluate")
    assert cc_train.main(src.argv(arm)) == 0
    run = only_run(src.out)
    assert evaluate.main(["--run", str(run), "--device", "cpu"]) == 0
    with open(run / "metrics_val.csv", newline="") as f:
        assert len(list(csv.DictReader(f))) == len(src.setup.val) * 3
    out = tmp_path / "evals"
    assert sweep.main(["--run", str(run), "--fold", "val", "--out", str(out), "--device", "cpu",
                       "--quick"]) == 0
    (ev,) = out.iterdir()
    assert load_run(ev)["status"] == "ok"
