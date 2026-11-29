"""The published checkpoints must reproduce episodes saved before the code was simplified.

tests/fixtures/reference_episodes.csv holds 122 episodes:
  - 103 sampled from the original sealed test-scenario runs (not included in this repository):
    two scenarios per policy in each single-stream condition, plus Always Move in all five conditions.
  - 19 two-stream episodes on validation seeds 1000 and 1001, covering all twelve policies, captured
    from the original evaluator, including a hash of the action sequence.
Every measurement must match exactly. Takes about a minute.
"""

import csv
import hashlib
from pathlib import Path

import pytest
import torch

from crossing2d.scenarios import condition_scenario, load_config
from crossing2d.simulator import run_episode
from evaluate import choose_action, load_model

with (Path(__file__).parent / "fixtures" / "reference_episodes.csv").open(newline="") as file:
    REFERENCE = list(csv.DictReader(file))
IDENTITY = ("source", "policy_id", "condition_id", "evaluation_seed", "actions_sha256")


@pytest.fixture(scope="module")
def config():
    torch.set_num_threads(1)
    return load_config()


@pytest.fixture(scope="module")
def models(config):
    return {policy_id: load_model(policy_id, config) for policy_id in {row["policy_id"] for row in REFERENCE}}


@pytest.mark.parametrize(
    "reference", REFERENCE, ids=lambda row: f"{row['policy_id']}-{row['condition_id']}-{row['evaluation_seed']}"
)
def test_episode_matches_original_run(reference, config, models):
    policy_id = reference["policy_id"]
    scenario = condition_scenario(config, int(reference["evaluation_seed"]), reference["condition_id"])
    metrics, actions = run_episode(
        config, scenario, lambda state: choose_action(policy_id, models[policy_id], state, config, scenario)
    )
    expected = {name: value for name, value in reference.items() if name not in IDENTITY}
    assert {name: "" if value is None else str(value) for name, value in metrics.items()} == expected
    if reference["actions_sha256"]:
        assert hashlib.sha256(bytes(actions)).hexdigest() == reference["actions_sha256"]
