"""Train one PPO or adapted-SARL model seed.

    python scripts/train.py ppo --model-seed 1101 --output-dir results/my_ppo/model_seed_1101
    python scripts/train.py sarl --model-seed 1101 --output-dir results/my_sarl/model_seed_1101

Each run directory receives:
    checkpoints/step_XXXXXXX/model.zip (PPO) or model.pt (SARL)
    validation/step_XXXXXXX/episodes.csv   every validation scenario, per checkpoint
    training_episodes.csv, training_updates.csv, run_summary.json
"""

import argparse
import csv
import hashlib
import json
import random
from collections import deque
from pathlib import Path

import numpy as np
import torch
from stable_baselines3 import PPO

from crossing2d.environment import CrossingEnv
from crossing2d.policies import ppo_action
from crossing2d.sarl import ValueNetwork, sarl_action, sarl_features
from crossing2d.scenarios import load_config, scenario_seeds, training_scenario
from crossing2d.simulator import run_episode


def derived_seed(namespace, model_seed, component, index=0):
    """A stable 63-bit seed for one purpose of one model seed.

    The namespaces used below ("ppo-a0-r0-v0", "adapted-sarl-r0-v0") are part of
    the published seed derivation; changing them changes every training run.
    """
    payload = f"{namespace}|{model_seed}|{component}|{index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big") & ((1 << 63) - 1)


def training_seed_order(config, model_seed):
    """Yield training scenario seeds forever: each pass visits every seed once, reshuffled.

    PPO and SARL use the same order for the same model seed.
    """
    epoch = 0
    while True:
        seeds = scenario_seeds(config, "train")
        random.Random(derived_seed("ppo-a0-r0-v0", model_seed, "scenario_epoch", epoch)).shuffle(seeds)
        yield from seeds
        epoch += 1


def append_rows(path, rows):
    if not rows:
        return
    is_new = not path.exists()
    with path.open("a", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        if is_new:
            writer.writeheader()
        writer.writerows(rows)


def validate(config, policy, seeds, output_dir, **identity):
    """Run the policy once on every given training-traffic scenario and save the episode rows."""
    rows = []
    for seed in seeds:
        metrics, _ = run_episode(config, training_scenario(config, seed), policy)
        rows.append({**identity, "seed": seed, **metrics})
    output_dir.mkdir(parents=True)
    append_rows(output_dir / "episodes.csv", rows)


def train_ppo(config, model_seed, output_dir, stop_after=None):
    settings = config["ppo"]
    initialization_seed = derived_seed("ppo-a0-r0-v0", model_seed, "model_initialization") % (2**32)
    env = CrossingEnv(config, training_seed_order(config, model_seed))
    random.seed(initialization_seed)
    np.random.seed(initialization_seed)
    torch.manual_seed(initialization_seed)
    torch.use_deterministic_algorithms(True)
    model = PPO(
        "MlpPolicy",
        env,
        learning_rate=settings["learning_rate"],
        n_steps=settings["rollout_steps"],
        batch_size=settings["batch_size"],
        n_epochs=settings["update_epochs"],
        gamma=settings["gamma"],
        gae_lambda=settings["gae_lambda"],
        clip_range=settings["clip_range"],
        normalize_advantage=True,
        ent_coef=settings["entropy_coefficient"],
        vf_coef=settings["value_coefficient"],
        max_grad_norm=settings["max_gradient_norm"],
        policy_kwargs={
            "activation_fn": torch.nn.Tanh,
            "net_arch": {"pi": settings["hidden_layers"], "vf": settings["hidden_layers"]},
        },
        seed=initialization_seed,
        device="cpu",
    )
    # Building the model seeds the global generators; optimization uses its own seeds.
    random.seed(derived_seed("ppo-a0-r0-v0", model_seed, "python_optimization"))
    np.random.seed(derived_seed("ppo-a0-r0-v0", model_seed, "numpy_optimization") % (2**32))
    torch.manual_seed(derived_seed("ppo-a0-r0-v0", model_seed, "torch_optimization"))

    total_decisions = min(config["training"]["environment_decisions"], stop_after or float("inf"))
    checkpoint_every = config["training"]["checkpoint_every"]
    validation_seeds = scenario_seeds(config, "validation")

    output_dir.mkdir(parents=True)
    checkpoint_steps = []
    while model.num_timesteps < total_decisions:
        model.learn(checkpoint_every, reset_num_timesteps=not checkpoint_steps)
        step = model.num_timesteps
        append_rows(output_dir / "training_episodes.csv", env.episode_log)
        env.episode_log = []
        losses = {name.removeprefix("train/"): float(value) for name, value in model.logger.name_to_value.items()}
        append_rows(output_dir / "training_updates.csv", [{"environment_decisions": step, **losses}])

        checkpoint = output_dir / "checkpoints" / f"step_{step:07d}" / "model.zip"
        checkpoint.parent.mkdir(parents=True)
        model.save(checkpoint)
        # Validate the saved file. PPO.load also reseeds the global random generators,
        # so removing this reload would change the rest of the training run.
        saved_model = PPO.load(checkpoint, device="cpu")
        validate(
            config,
            lambda state: ppo_action(saved_model, state, config),
            validation_seeds,
            output_dir / "validation" / f"step_{step:07d}",
            model_seed=model_seed,
            checkpoint_step=step,
        )
        checkpoint_steps.append(step)
    return checkpoint_steps


def td_update(network, target_network, optimizer, batch, config):
    """One gradient step on the squared TD error of a batch of (state, reward, next_state, done)."""
    settings = config["sarl"]
    discount = settings["gamma"] ** (config["world"]["timestep_s"] * config["pedestrian"]["speed_mps"])
    # The network takes one vehicle count per forward pass, so group the batch by vehicle count.
    groups = {}
    for transition in batch:
        groups.setdefault(len(transition[0].vehicles), []).append(transition)
    optimizer.zero_grad(set_to_none=True)
    loss = torch.zeros(())
    for group in groups.values():
        predictions = network(torch.cat([sarl_features(state, config) for state, _, _, _ in group])).reshape(-1)
        targets = []
        with torch.no_grad():
            for _, reward, next_state, done in group:
                bootstrap = 0.0
                if not done and len(next_state.vehicles) > 0:
                    bootstrap = float(target_network(sarl_features(next_state, config)).item())
                targets.append(reward + (0.0 if done else discount * bootstrap))
        targets = torch.tensor(targets, dtype=torch.float32)
        loss = loss + torch.mean((predictions - targets) ** 2) * (len(group) / len(batch))
    loss.backward()
    torch.nn.utils.clip_grad_norm_(network.parameters(), settings["max_gradient_norm"])
    optimizer.step()
    return float(loss.item())


def train_sarl(config, model_seed, output_dir, stop_after=None):
    settings = config["sarl"]
    seeds = {
        purpose: derived_seed("adapted-sarl-r0-v0", model_seed, purpose)
        for purpose in ("python", "numpy", "torch", "replay", "exploration")
    }
    random.seed(seeds["python"])
    np.random.seed(seeds["numpy"] % (2**32))
    torch.manual_seed(seeds["torch"])
    torch.use_deterministic_algorithms(True)

    total_decisions = min(config["training"]["environment_decisions"], stop_after or float("inf"))
    checkpoint_every = config["training"]["checkpoint_every"]
    learning_starts = settings["learning_starts"]
    target_update_every = settings["target_update_every"]
    validation_seeds = scenario_seeds(config, "validation")

    env = CrossingEnv(config, training_seed_order(config, model_seed))
    network = ValueNetwork(settings)
    target_network = ValueNetwork(settings)
    target_network.load_state_dict(network.state_dict())
    optimizer = torch.optim.Adam(network.parameters(), lr=settings["learning_rate"])
    replay = deque(maxlen=settings["replay_capacity"])
    replay_rng = random.Random(seeds["replay"])
    exploration_rng = random.Random(seeds["exploration"])

    output_dir.mkdir(parents=True)
    decisions = gradient_updates = 0
    losses = []
    checkpoint_steps = []
    while decisions < total_decisions:
        env.reset()
        done = False
        while not done and decisions < total_decisions:
            state = env.simulator.state()
            fraction = min(1.0, max(0.0, decisions / settings["epsilon_decay_decisions"]))
            epsilon = settings["epsilon_start"] + fraction * (settings["epsilon_end"] - settings["epsilon_start"])
            if exploration_rng.random() < epsilon:
                action = exploration_rng.randrange(2)
            else:
                action = sarl_action(network, state, config)
            _, reward, terminated, truncated, _ = env.step(action)
            done = terminated or truncated
            if len(state.vehicles) > 0:  # the network cannot evaluate a state without vehicles
                replay.append((state, reward, env.simulator.state(), done))
            decisions += 1

            if (
                decisions >= learning_starts
                and decisions % settings["train_every"] == 0
                and len(replay) >= settings["batch_size"]
            ):
                batch = replay_rng.sample(list(replay), settings["batch_size"])
                losses.append(td_update(network, target_network, optimizer, batch, config))
                gradient_updates += 1
            if decisions % target_update_every == 0:
                target_network.load_state_dict(network.state_dict())
            if decisions % checkpoint_every == 0:
                checkpoint = output_dir / "checkpoints" / f"step_{decisions:07d}" / "model.pt"
                checkpoint.parent.mkdir(parents=True)
                torch.save(network.state_dict(), checkpoint)
                saved_network = ValueNetwork(settings)  # validate the saved file
                saved_network.load_state_dict(torch.load(checkpoint, map_location="cpu", weights_only=True))
                validate(
                    config,
                    lambda state: sarl_action(saved_network, state, config),
                    validation_seeds,
                    output_dir / "validation" / f"step_{decisions:07d}",
                    model_seed=model_seed,
                    checkpoint_step=decisions,
                )
                update = {
                    "environment_decisions": decisions,
                    "gradient_updates": gradient_updates,
                    "replay_size": len(replay),
                    "epsilon": epsilon,
                    "mean_td_loss_since_checkpoint": sum(losses) / len(losses) if losses else None,
                }
                append_rows(output_dir / "training_updates.csv", [update])
                losses = []
                checkpoint_steps.append(decisions)
        append_rows(output_dir / "training_episodes.csv", env.episode_log)
        env.episode_log = []
    return checkpoint_steps


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("family", choices=("ppo", "sarl"))
    parser.add_argument(
        "--model-seed", type=int, required=True, help="e.g. one of the model seeds in configs/experiment.toml"
    )
    parser.add_argument("--output-dir", type=Path, required=True, help="must not exist yet")
    parser.add_argument(
        "--stop-after",
        type=int,
        help="end a normal run after this many decisions; every other setting is unchanged, so the checkpoints "
        "up to that point are the same as in a full run",
    )
    args = parser.parse_args()
    config = load_config()
    train = train_ppo if args.family == "ppo" else train_sarl
    checkpoint_steps = train(config, args.model_seed, args.output_dir, stop_after=args.stop_after)
    summary = {"family": args.family, "model_seed": args.model_seed, "checkpoint_steps": checkpoint_steps}
    (args.output_dir / "run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary))


if __name__ == "__main__":
    main()
