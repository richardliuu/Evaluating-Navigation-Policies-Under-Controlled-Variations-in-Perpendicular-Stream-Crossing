"""Evaluate the published policies on the five paper conditions.

    python scripts/evaluate.py --policies all --split test --output-dir results/my_paper_run

Twelve policies: always_move, predictive_gap, and PPO and adapted SARL for each
of the five model seeds (ppo-1101, adapted_sarl-1101, ...). Every policy sees the same
traffic for a given condition and scenario seed. Writes one row per episode to
<output-dir>/episodes.csv.
"""

import argparse
import csv
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from crossing2d.policies import nearest_arrivals, ppo_action, predictive_gap_action
from crossing2d.sarl import ValueNetwork, sarl_action
from crossing2d.scenarios import condition_scenario, load_config, scenario_seeds
from crossing2d.simulator import ID, MOVE, run_episode

CHECKPOINTS = Path(__file__).resolve().parents[1] / "artifacts"
# Training step of the published checkpoints, selected on the validation scenarios.
PPO_STEP = 819200
SARL_STEP = 716800


def checkpoint_path(policy_id, sarl_run_dir=None):
    """The checkpoint file of a learned policy (None for the two baselines).

    By default the published checkpoints; with sarl_run_dir, SARL is loaded from a
    train.py run directory (<dir>/model_seed_<seed>/checkpoints/step_<SARL_STEP>/model.pt).
    """
    family, _, model_seed = policy_id.partition("-")
    if family == "ppo":
        return CHECKPOINTS / "ppo" / f"seed_{model_seed}_step_{PPO_STEP:07d}.zip"
    if family == "adapted_sarl" and sarl_run_dir is not None:
        return sarl_run_dir / f"model_seed_{model_seed}" / "checkpoints" / f"step_{SARL_STEP:07d}" / "model.pt"
    if family == "adapted_sarl":
        return CHECKPOINTS / "adapted_sarl" / f"seed_{model_seed}_step_{SARL_STEP:07d}.pt"
    return None


def load_model(policy_id, config, path=None):
    """Load a learned policy (default: its published checkpoint); the two baselines have none."""
    path = path or checkpoint_path(policy_id)
    if path is None:
        return None
    if policy_id.startswith("ppo"):
        return PPO.load(path, device="cpu")
    network = ValueNetwork(config["sarl"])
    network.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return network


def choose_action(policy_id, model, state, config, scenario):
    if policy_id == "always_move":
        return MOVE
    if policy_id == "predictive_gap":
        return predictive_gap_action(state, config, scenario["stream_y"])
    if policy_id.startswith("ppo"):
        return ppo_action(model, state, config)
    # In the paper evaluation SARL, like PPO and Predictive Gap, sees at most four vehicles.
    nearest = nearest_arrivals(state.vehicles, config)
    nearest = nearest[np.argsort(nearest[:, ID])]
    return sarl_action(model, state._replace(vehicles=nearest), config)


def main():
    config = load_config()
    groups = {
        "baselines": ["always_move", "predictive_gap"],
        "ppo": [f"ppo-{seed}" for seed in config["seeds"]["model"]],
        "sarl": [f"adapted_sarl-{seed}" for seed in config["seeds"]["model"]],
    }
    groups["all"] = groups["baselines"] + groups["ppo"] + groups["sarl"]

    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--policies", nargs="+", required=True, help="all, baselines, ppo, sarl, or policy IDs")
    parser.add_argument(
        "--conditions", nargs="+", choices=list(config["conditions"]), default=list(config["conditions"])
    )
    parser.add_argument("--split", choices=("validation", "test"), required=True, help="the paper uses test")
    parser.add_argument("--limit", type=int, help="only the first N scenario seeds of the split")
    parser.add_argument("--output-dir", type=Path, required=True, help="must not exist yet")
    parser.add_argument(
        "--sarl-run-dir", type=Path, help="load SARL from this train.py run directory instead of the published files"
    )
    args = parser.parse_args()

    torch.set_num_threads(1)  # the setting under which the paper results were produced
    policy_ids = [policy_id for name in args.policies for policy_id in groups.get(name, [name])]
    unknown = set(policy_ids) - set(groups["all"])
    if unknown:
        parser.error(f"unknown policies: {sorted(unknown)}")
    paths = {policy_id: checkpoint_path(policy_id, args.sarl_run_dir) for policy_id in policy_ids}
    models = {policy_id: load_model(policy_id, config, paths[policy_id]) for policy_id in policy_ids}
    seeds = scenario_seeds(config, args.split)[: args.limit]

    args.output_dir.mkdir(parents=True)
    with (args.output_dir / "episodes.csv").open("w", newline="", encoding="utf-8") as file:
        writer = None
        for condition in args.conditions:
            for seed in seeds:
                scenario = condition_scenario(config, seed, condition)
                for policy_id in policy_ids:
                    model = models[policy_id]
                    metrics, _ = run_episode(
                        config, scenario, lambda state: choose_action(policy_id, model, state, config, scenario)
                    )
                    family, _, model_seed = policy_id.partition("-")
                    row = {
                        "policy_id": policy_id,
                        "policy_family": family,
                        "training_seed": model_seed if model is not None else "",
                        "condition_id": condition,
                        "evaluation_seed": seed,
                        **metrics,
                    }
                    if writer is None:
                        writer = csv.DictWriter(file, fieldnames=list(row))
                        writer.writeheader()
                    writer.writerow(row)
                    file.flush()
            print(f"Finished {condition}", flush=True)


if __name__ == "__main__":
    main()
