# Evaluating Navigation Policies Under Controlled Variations in Perpendicular Stream Crossing

A pedestrian (the agent) walks from a fixed start to a goal across one or two
streams of vehicles, choosing STOP or MOVE every 0.02 s. This repository
evaluates the four policies of the paper (Always Move, Predictive Gap, PPO and
adapted SARL) on the five traffic conditions, and can retrain the two learned
policies.

## Install

Use Python 3.10 through 3.13. From the root of the `rl_traffic` checkout, run
`cd release`. Run the remaining commands in this README from that directory.

Use pip's default editable mode (`pip install -e .`). The code reads `configs/`
and `third_party/` from the checkout, and the commands below run scripts from
`scripts/`. A wheel omits these files, and strict editable mode resolves the
asset paths under `build/`.

This command installs the package and pytest.

```powershell
python -m pip install -e ".[dev]"
```

The paper used Python 3.10.11 on Windows 11. To install those versions:

```powershell
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
```

## Evaluations

The ten evaluated checkpoints are in `artifacts/` (PPO step 819,200 and adapted
SARL step 716,800, five seeds each), so no training is needed.

```powershell
# 12 policy instances x 5 conditions x 300 test scenarios = 18,000 episodes (a few CPU hours)
python scripts\evaluate.py --policies all --split test --output-dir results\my_paper_run
python scripts\analyze.py --input-dir results\my_paper_run --output-dir results\my_paper_analysis
```

`analyze.py` needs the complete 18,000 episodes and writes `table2.csv`
(Table 2), `figure2.*` and `figure3.*`. Learned-policy rates are averaged over
the five model seeds with equal weight; Figure 3 pools the 1,500 episodes of each
model seed. Figure 2 shifts in `figure2.csv` are computed from unrounded rates
(giving -84.1 and -78.7 pp for PPO in H1-D0-S1 and H2-D0-S2, vs. -84.0 and
-78.6 pp in the paper from subtracting rounded Table 2 percentages).
`--conditions` runs conditions separately (for example in
parallel); pass `--input-dir` several times to combine them. Output directories
must not exist yet. For a quick check that evaluation runs:

```powershell
python scripts\evaluate.py --policies all --split validation --limit 1 --output-dir results\my_smoke
```

## Behaviour the results depend on

- **Time.** Physics and decisions use 0.02 s steps. Each episode starts with a
  5 s warm-up (250 steps) in which traffic runs and the pedestrian cannot move,
  followed by at most 20 s (1,000 decisions).
- **Step order.** The pedestrian moves, vehicles move, due vehicles spawn,
  vehicles whose centre is beyond x = 40 m are removed, then the outcome is
  decided: collision before goal entry before timeout. Collision and goal entry
  are tested along the whole movement of the step, not only at its end.
- **Floating point.** Sums over vehicles are accumulated one by one in
  vehicle-ID order, and scalar geometry uses `math` functions; replacing these
  with NumPy reductions changes the last digits.
- **PPO.** 19 float32 observation values clipped to [-1, 1], built from the four
  vehicles with the earliest predicted arrival at the conflict region (ties by
  vehicle ID); deterministic action.
- **Predictive Gap.** The same four-vehicle selection (`predictive_gap_action`).
- **Adapted SARL.** CrowdNav value network (`third_party/`) with a numerically
  stable version of its masked attention softmax; 13 features per vehicle; STOP
  and MOVE scored by a one-step constant-velocity look-ahead with reward +1 for
  goal entry and -1 for collision, discount 0.9^(0.02 x 1.5); ties go to STOP;
  with no vehicle present the action is MOVE. 
- **Training.** Scenario order, exploration, replay sampling and initialization
  use seeds derived from the model seed (`derived_seed` in `train.py`). During
  PPO training each checkpoint is reloaded from disk before validation, which
  reseeds the global random generators.

## Training

Run one command per model seed (1101, 2202, 3303, 4404, 5505).

```powershell
python scripts\train.py ppo --model-seed 1101 --output-dir results\my_ppo\model_seed_1101
python scripts\train.py sarl --model-seed 1101 --output-dir results\my_sarl\model_seed_1101
```

Each run makes 1,024,000 environment decisions on the training scenarios (seeds
0-999, reshuffled on every pass) and saves a checkpoint every 51,200, each run
once on the 200 validation scenarios (seeds 1000-1199). Test scenarios
(1200-1499) are never used in training or selection. For the paper, training
ran on CPU on a laptop (AMD Ryzen 5 7535HS): about 36-41 minutes per seed for
PPO and 6-12 hours per seed for SARL. A run directory contains:

```text
checkpoints/step_XXXXXXX/model.zip|model.pt
validation/step_XXXXXXX/episodes.csv     one row per validation scenario
training_episodes.csv                    one row per training episode
training_updates.csv                     losses per checkpoint interval
run_summary.json
```

`--stop-after N` ends a run after N decisions without changing any other
setting, so its checkpoints are the first checkpoints of a full run; stopping at
the first checkpoint (`--stop-after 51200`) takes a few minutes for PPO and
roughly 10-20 minutes for SARL.

**Choosing the checkpoint step.** One step is shared by all five model seeds:

```powershell
python scripts\select_checkpoints.py --family sarl --runs-dir results\my_sarl --output results\my_sarl_selection.json --no-collision-limits
```

By default (the rule declared before training) the selector takes the step with
the highest mean validation success rate among steps whose collision rate is at
most 5% pooled over seeds and 10% for any single seed, and selects nothing if no
step meets these limits. With `--no-collision-limits` it ranks every step by
mean validation success (ties: fewer collisions, fewer timeouts, shorter waiting
time of successful episodes, earlier step).

**How the published steps were chosen.** PPO 819,200 and adapted SARL 716,800
were chosen by highest mean validation success across the five seeds without
the collision limits, i.e. the `--no-collision-limits` rule. This departs from
the declared rule: no PPO step met the collision limits.

**Reproducibility of training.** Retraining adapted SARL can give qualitatively
different policies for the same seed.

**Evaluating new models.** `evaluate.py` loads PPO only from the published
checkpoints at step 819,200. It loads adapted SARL at step 716,800 from the
published checkpoints by default. Set `--sarl-run-dir results\my_sarl` to load
adapted SARL from your own run at
`model_seed_<seed>/checkpoints/step_0716800/model.pt`.
These fixed steps rule out checkpoints from other steps, including those
from a run stopped at `--stop-after 51200`.

```powershell
python scripts\evaluate.py --policies sarl --split test --sarl-run-dir results\my_sarl --output-dir results\my_sarl_eval
```

## Layout

```text
configs/experiment.toml       every setting: world, traffic, conditions, seeds, hyperparameters
scripts/
  evaluate.py                 run policies on the paper conditions -> episodes.csv
  analyze.py                  episodes.csv -> Table 2, Figure 2, Figure 3
  train.py                    train one PPO or SARL model seed
  select_checkpoints.py       choose the checkpoint step from validation episodes
  inspect_episode.py          watch a scenario, record a trace, or replay a trace
src/crossing2d/
  scenarios.py                config loading; seed -> vehicle spawn schedule
  geometry.py                 circle/rectangle collision and distance
  simulator.py                Simulator (one physics step) and run_episode (measurements)
  policies.py                 Predictive Gap and the PPO observation
  sarl.py                     adapted SARL value network and action choice
  environment.py              Gymnasium environment used for training
  rendering.py                Matplotlib view used by scripts/inspect_episode.py
artifacts/                    the ten evaluated checkpoints (ppo/, adapted_sarl/) and their manifest
results/
tests/                        includes 122 reference episodes from the original runs
third_party/                  pinned CrowdNav source (SARL network layers, MIT license)
```

## Tests

```powershell
python -m pytest -q          # about a minute; reruns 122 reference episodes
```

## License

Code and checkpoints are released under the MIT license
(`LICENSE`). The vendored CrowdNav source in `third_party/vita_crowdnav/` keeps
its own MIT license.

## Citation

If you use this code or the released checkpoints in your work, please cite the
paper. The citation is also available in [CITATION.cff](CITATION.cff).

```bibtex
@inproceedings{liu2026evaluating,
  title     = {Evaluating Navigation Policies Under Controlled Variations in Perpendicular Stream Crossing},
  author    = {Liu, Richard and Lu, Roy},
  booktitle = {New in Machine Learning ({NewInML}) at {NeurIPS} 2026},
  year      = {2026}
}
```
