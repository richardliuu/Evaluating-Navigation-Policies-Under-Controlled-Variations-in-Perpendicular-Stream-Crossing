"""Adapted SARL: the CrowdNav attention value network choosing between STOP and MOVE."""

import math
import sys
from pathlib import Path

import torch

from crossing2d.geometry import box_around, pedestrian_hits_vehicle, segment_box_entry
from crossing2d.scenarios import INSTALL_HINT
from crossing2d.simulator import MOVE, SPEED, STOP, State, X, Y

# The network layers come unchanged from the pinned CrowdNav source.
CROWDNAV_SOURCE = Path(__file__).resolve().parents[2] / "third_party" / "vita_crowdnav" / "20d6780"
if not CROWDNAV_SOURCE.is_dir():
    raise ImportError(f"CrowdNav source not found: {CROWDNAV_SOURCE}. {INSTALL_HINT}.")
sys.path.insert(0, str(CROWDNAV_SOURCE))
from crowd_nav.policy.sarl import ValueNetwork as CrowdNavValueNetwork  # noqa: E402


def masked_softmax(scores):
    """Attention weights over agents, ignoring scores that are exactly zero.

    Equal to CrowdNav's exp(score) * (score != 0) / sum, but it does not
    underflow to 0 / 0 when all scores are very negative.
    """
    # All-zero scores yield NaN weights (and thus STOP); kept for exact reproduction.
    return torch.softmax(scores.masked_fill(scores == 0, float("-inf")), dim=1)


class ValueNetwork(CrowdNavValueNetwork):
    """CrowdNav's SARL value network with the numerically stable attention softmax."""

    def __init__(self, sarl_config):
        super().__init__(
            input_dim=13,
            self_state_dim=6,
            mlp1_dims=sarl_config["mlp1_dims"],
            mlp2_dims=sarl_config["mlp2_dims"],
            mlp3_dims=sarl_config["mlp3_dims"],
            attention_dims=sarl_config["attention_dims"],
            with_global_state=True,
            cell_size=1.0,  # occupancy-map settings; the map is not used
            cell_num=1,
        )

    def forward(self, state):
        """state has shape (batch, vehicles, 13); returns one value per batch row."""
        batch, agents, _ = state.shape
        self_state = state[:, 0, : self.self_state_dim]
        mlp1_output = self.mlp1(state.reshape(batch * agents, -1))
        mlp2_output = self.mlp2(mlp1_output)

        global_state = torch.mean(mlp1_output.reshape(batch, agents, -1), 1, keepdim=True)
        global_state = global_state.expand(batch, agents, self.global_state_dim).reshape(batch * agents, -1)
        scores = self.attention(torch.cat([mlp1_output, global_state], dim=1)).reshape(batch, agents)
        weights = masked_softmax(scores).unsqueeze(2)

        weighted_feature = torch.sum(weights * mlp2_output.reshape(batch, agents, -1), dim=1)
        return self.mlp3(torch.cat([self_state, weighted_feature], dim=1))


def sarl_features(state, config):
    """One 13-value row per vehicle, in a frame rotated so the goal lies along +x.

    Row: distance to goal, preferred speed, heading (0), pedestrian radius,
    pedestrian velocity (2), vehicle position (2), vehicle velocity (2),
    vehicle radius, center distance, sum of radii. A vehicle's radius is the
    half diagonal of its rectangle. Returns a tensor of shape (1, N, 13).
    """
    pedestrian_x = config["pedestrian"]["start"][0]
    radius = config["pedestrian"]["radius_m"]
    goal_dx = config["goal"]["center"][0] - pedestrian_x
    goal_dy = config["goal"]["center"][1] - state.pedestrian_y
    rotation = math.atan2(goal_dy, goal_dx)
    cos, sin = math.cos(rotation), math.sin(rotation)
    pedestrian_vx, pedestrian_vy = 0.0, state.pedestrian_speed
    vehicle_radius = math.hypot(*config["vehicle"]["half_extent"])
    rows = []
    for vehicle in state.vehicles.tolist():
        dx = vehicle[X] - pedestrian_x
        dy = vehicle[Y] - state.pedestrian_y
        vehicle_vx, vehicle_vy = vehicle[SPEED], 0.0
        rows.append(
            [
                math.hypot(goal_dx, goal_dy),
                config["pedestrian"]["speed_mps"],
                0.0,
                radius,
                pedestrian_vx * cos + pedestrian_vy * sin,
                pedestrian_vy * cos - pedestrian_vx * sin,
                dx * cos + dy * sin,
                dy * cos - dx * sin,
                vehicle_vx * cos + vehicle_vy * sin,
                vehicle_vy * cos - vehicle_vx * sin,
                vehicle_radius,
                math.hypot(dx, dy),
                radius + vehicle_radius,
            ]
        )
    return torch.tensor([rows], dtype=torch.float32)


def sarl_action(network, state, config):
    """Score STOP and MOVE by a one-step look-ahead and take the better one (ties: STOP).

    Each action is projected one step ahead with vehicles keeping their current
    speed. Its score is the projected step's reward (+1 goal, -1 collision,
    else 0) plus the discounted network value of the projected state.
    """
    if len(state.vehicles) == 0:
        return MOVE  # the attention network needs at least one vehicle
    dt = config["world"]["timestep_s"]
    walking_speed = config["pedestrian"]["speed_mps"]
    discount = config["sarl"]["gamma"] ** (dt * walking_speed)
    radius = config["pedestrian"]["radius_m"]
    pedestrian_x = config["pedestrian"]["start"][0]
    goal_half_extent = config["goal"]["half_extent"]
    goal_box = box_around(config["goal"]["center"], (goal_half_extent[0] + radius, goal_half_extent[1] + radius))

    scores = []
    for action in (STOP, MOVE):
        speed = walking_speed if action == MOVE else 0.0
        vehicles = state.vehicles.copy()
        vehicles[:, X] += vehicles[:, SPEED] * dt
        projected = State(state.tick + 1, None, state.pedestrian_y + speed * dt, speed, vehicles)

        start, end = (pedestrian_x, state.pedestrian_y), (pedestrian_x, projected.pedestrian_y)
        collision = any(
            pedestrian_hits_vehicle(
                start, end, (before[X], before[Y]), (after[X], after[Y]), config["vehicle"]["half_extent"], radius
            )
            for before, after in zip(state.vehicles.tolist(), vehicles.tolist())
        )
        if collision:
            reward = -1.0
        elif segment_box_entry(start, end, goal_box) is not None:
            reward = 1.0
        else:
            reward = 0.0
        with torch.no_grad():
            value = float(network(sarl_features(projected, config)).item())
        scores.append(reward + discount * value)
    return MOVE if scores[MOVE] > scores[STOP] else STOP
