import numpy as np
import pytest

from crossing2d.environment import CrossingEnv
from crossing2d.geometry import pedestrian_hits_vehicle, pedestrian_vehicle_separation
from crossing2d.scenarios import condition_scenario, load_config, training_scenario
from crossing2d.simulator import MOVE, Simulator
from inspect_episode import record_trace, replay_trace

VEHICLE_HALF_EXTENT = (1.25, 0.5)


@pytest.fixture(scope="module")
def config():
    return load_config()


def test_collision_is_detected_when_a_vehicle_passes_through_within_one_step():
    assert pedestrian_hits_vehicle((0.0, 0.0), (0.0, 0.0), (-2.0, 0.0), (2.0, 0.0), VEHICLE_HALF_EXTENT, 0.5)


def test_near_miss_is_not_a_collision():
    assert not pedestrian_hits_vehicle((0.0, 0.0), (0.0, 0.0), (-2.0, 1.01), (2.0, 1.01), VEHICLE_HALF_EXTENT, 0.5)
    assert pedestrian_vehicle_separation((0.0, 0.0), (0.0, 1.01), VEHICLE_HALF_EXTENT, 0.5) == pytest.approx(0.01)


def test_pedestrian_is_held_during_warmup(config):
    simulator = Simulator(config, training_scenario(config, 0))
    for _ in range(simulator.warmup_ticks):
        state = simulator.step(MOVE)
    assert state.pedestrian_y == config["pedestrian"]["start"][1]
    assert simulator.step(MOVE).pedestrian_y > config["pedestrian"]["start"][1]


def test_conditions_share_traffic_drawn_from_the_same_seed(config):
    dense = condition_scenario(config, 1200, "H1-D0-S1")
    sparse = condition_scenario(config, 1200, "H3-D0-S1")
    two_streams = condition_scenario(config, 1200, "H2-D0-S2")
    assert dense["vehicle_speed"] == sparse["vehicle_speed"] == two_streams["vehicle_speed"]
    assert dense["spawn_ticks"][0] == sparse["spawn_ticks"][0]
    assert len(dense["spawn_ticks"]) > len(sparse["spawn_ticks"])
    assert set(two_streams["spawn_streams"]) == {0, 1}


def test_training_environment_episode(config):
    """Always MOVE on training scenario 1000 collides after 9 decisions (value from the original code)."""
    env = CrossingEnv(config)
    observation, _ = env.reset(seed=1000)
    assert observation.shape == (19,) and observation.dtype == np.float32
    terminated = truncated = False
    while not (terminated or truncated):
        observation, reward, terminated, truncated, info = env.step(MOVE)
    assert terminated and reward == -1.0 and info["outcome"] == "collision"
    assert env.episode_log == [
        {"scenario_seed": 1000, "outcome": "collision", "agent_decisions": 9, "move_fraction": 1.0}
    ]


def test_missing_configuration_explains_the_required_installation(tmp_path):
    with pytest.raises(FileNotFoundError, match="editable mode"):
        load_config(tmp_path / "experiment.toml")


def test_recorded_trace_replays_exactly(config, tmp_path):
    path = tmp_path / "episode.jsonl"
    record_trace(config, "H2-D1-S1", 1200, MOVE, path)
    replay_trace(config, path)
