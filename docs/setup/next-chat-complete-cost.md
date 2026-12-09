# Handoff: complete input cost study (spec 0009), from KAGGLE.md step 7

Written 2026-12-09 at the end of the chat that ran KAGGLE.md steps 0 to 6. Branch `feat/complete-input-cost`, pushed. Runbook: `experiments/0010-complete-cost/KAGGLE.md`.

## Done (steps 0 to 6, all run by Claude at your request)

| Step | Result |
|---|---|
| 0 | Pilot COMMIT `7a367a134b4440b92d33531ec99a8eac30affbf1` |
| 1 | E8 measure `cc-e8-measure` v2: 1160.0 MiB, 0.799 s/iter, 2.4 s val per case, projected 9.6 h (table in KAGGLE.md) |
| 2 | E9 seed 42 `cc-e9-seed-42`: run `20261206-050341-0d5f56b8`, PASS (3.65 h). E3x seed 42 `cc-e3x-seed-42`: run `20261206-124541-f01c1efb`, PASS (3.69 h) |
| 3 | E8 seed 42: `cc-e8-seed-42-train` (10.9 h, one session, no resume), run `20261208-002238-54c0d15f`; scored in `cc-e8-seed-42-score`, PASS |
| 4 | All copied to `results/0010-complete-cost/` (byte identical). `check_complete_cost.py` PASS 3 runs. `select.py` twice, byte identical (sha256 `fdcb4359…`): eligible e3x, e8; **chosen e8**. Committed `f533bd7` |
| 5 | Proof `cc-proof` at `f533bd7`: `proof PASS` on Tesla T4 580.178.04 (1.54 h) |
| 6 | Tag `prereg-v2` on `caea2c9` (tag object `f3bf2422a29c6a5e78a6b87929bcd7bd478cc8aa`), pushed, GitHub Release made. Recorded `84638fe` |

Pilot val, seed 42 (complete_tcet / incomplete): E1 0.8648 / 0.4665, E3 0.8519 / 0.7408, E8 0.8584 / 0.7449, E9 0.8675 / 0.7212, E3x 0.8535 / 0.7418.

## Next: step 7, E8 seeds 43 and 44 (only E8 goes on, AC-9)

Notebooks are built but **not pushed**, in `~/kaggle-cc/` (COMMIT = tagged commit `caea2c97bcb51e814917091ccbccefeca5d49085`):

- `cc-e8-seed-43-train` (blocks 1,2,3,5), then `cc-e8-seed-43-score` (blocks 1,2,3,7,6, kernel source = the train notebook)
- the same for seed 44

Each training is about 11 h (seed 42 took 10.9 h, close to the 12 h limit), each scoring about 2.5 h. Start a training only with at least 12 h of quota left. Kaggle runs at most 2 GPU sessions at once.

How to run (the way this chat did it, Kaggle CLI needs `dangerouslyDisableSandbox`):

```bash
kaggle kernels push -p ~/kaggle-cc/cc-e8-seed-43-train
~/kaggle-cc/checkpush.sh cc-e8-seed-43-train     # settings + cells identical to the local copy
kaggle kernels status muhammadnomanned/cc-e8-seed-43-train
# when done: kaggle kernels output <slug> -p DIR --file-pattern '.*\.log$', read only PASS/FAIL and status lines
```

Generator: `~/kaggle-cc/mknb.py` (builds a notebook from the python blocks of KAGGLE.md). If a session dies, use the resume cell (block 8) and record the reason in the tracker.

## Then steps 8 to 11 (see KAGGLE.md)

8. Copy back seeds 43 and 44, `check_eval.py --run`, fill `runs.toml` `[e8]` seed43/seed44, `check_complete_cost.py`, commit `runs.toml`, then `compare_v2.py --fold val`.
9. Pin, preflight (`compare_v2.py --fold test --preflight`), upload.
10. The one test look of the E8 runs (`open_test.py --open-test`). **Ask the human before this step.**
11. Copy back, test compare, `make_table.py`, record the look.

## Rules to keep

- Never fabricate. Records say Claude ran a step. Mask numbers when reading logs before a compare is due.
- No background watcher loops: the human will say when a notebook finishes (token cost).
- `git add` explicit paths only. Update `context/progress-tracker.md` with every step.
- Open: verify.md line "test_complete_cost_compare.py → 42 passed" is stale (51 pass now).
