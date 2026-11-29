"""Gymnasium environment for training on the nominal single-stream traffic."""

import gymnasium as gym
import numpy as np

from crossing2d.policies import OBSERVATION_SIZE, ppo_observation
from crossing2d.scenarios import training_scenario
from crossing2d.simulator import MOVE, STOP, Simulator


class CrossingEnv(gym.Env):
    """Actions: 0 = STOP, 1 = MOVE. Observations: see policies.ppo_observation.

    If scenario_seeds (an iterator) is given, every reset takes its next seed
    and ignores the seed argument. Finished episodes are appended to
    episode_log as one summary dict each.
    """

    def __init__(self, config, scenario_seeds=None):
        self.config = config
        self.scenario_seeds = scenario_seeds
        self.action_space = gym.spaces.Discrete(2)
        self.observation_space = gym.spaces.Box(-1.0, 1.0, shape=(OBSERVATION_SIZE,), dtype=np.float32)
        self.episode_log = []
        self.simulator = None

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.scenario_seeds is not None:
            seed = next(self.scenario_seeds)
        elif seed is None:
            seed = int(self.np_random.integers(0, np.iinfo(np.int64).max))
        self.scenario_seed = seed
        self.simulator = Simulator(self.config, training_scenario(self.config, seed))
        for _ in range(self.simulator.warmup_ticks):
            self.simulator.step(STOP)
        self.moves = 0
        return ppo_observation(self.simulator.state(), self.config), {"scenario_seed": seed}

    def step(self, action):
        state = self.simulator.step(int(action))
        self.moves += int(action) == MOVE
        reward = 0.0 if state.outcome is None else float(self.config["reward"][state.outcome])
        if state.outcome is not None:
            decisions = state.tick - self.simulator.warmup_ticks
            self.episode_log.append(
                {
                    "scenario_seed": self.scenario_seed,
                    "outcome": state.outcome,
                    "agent_decisions": decisions,
                    "move_fraction": self.moves / decisions,
                }
            )
        terminated = state.outcome in ("success", "collision")
        truncated = state.outcome == "timeout"
        return ppo_observation(state, self.config), reward, terminated, truncated, {"outcome": state.outcome}
