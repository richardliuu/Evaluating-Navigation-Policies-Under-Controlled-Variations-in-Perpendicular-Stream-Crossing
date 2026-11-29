"""The crossing simulator, and the episode loop that measures a policy.

Each physics step (0.02 s):
    1. the pedestrian moves forward (MOVE) or stays (STOP); it is held during warm-up
    2. vehicles move along their stream, optionally with random acceleration
    3. scheduled vehicles spawn, and vehicles past the despawn line are removed
    4. the episode ends on collision, else on reaching the goal, else on timeout
"""

import random
from typing import NamedTuple

import numpy as np

from crossing2d.geometry import box_around, pedestrian_hits_vehicle, pedestrian_vehicle_separation, segment_box_entry

STOP, MOVE = 0, 1

# Columns of the vehicle array: one row per active vehicle, ordered by ID.
ID, X, Y, SPEED, STREAM = range(5)


class State(NamedTuple):
    """What a policy may observe. The pedestrian only moves along y."""

    tick: int  # physics steps since the start of the episode, warm-up included
    outcome: str | None  # None while running, else "success", "collision" or "timeout"
    pedestrian_y: float
    pedestrian_speed: float
    vehicles: np.ndarray  # shape (N, 5), columns ID, X, Y, SPEED, STREAM


class Simulator:
    def __init__(self, config, scenario):
        self.config = config
        self.scenario = scenario
        self.dt = config["world"]["timestep_s"]
        self.warmup_ticks = config["episode"]["warmup_ticks"]
        self.final_tick = self.warmup_ticks + config["episode"]["horizon_ticks"]
        self.pedestrian_x, self.pedestrian_y = config["pedestrian"]["start"]
        self.pedestrian_speed = 0.0
        self.radius = config["pedestrian"]["radius_m"]
        self.vehicle_half_extent = config["vehicle"]["half_extent"]
        goal_half_extent = config["goal"]["half_extent"]
        self.goal_box = box_around(
            config["goal"]["center"], (goal_half_extent[0] + self.radius, goal_half_extent[1] + self.radius)
        )
        self.tick = 0
        self.outcome = None
        self.collision_stream = None  # stream of the vehicle that hit the pedestrian
        self.vehicles = np.empty((0, 5))
        self.spawned = 0
        # Per active vehicle when accelerations are enabled: [random generator, acceleration, age in ticks].
        self.dynamics = []

    def state(self):
        return State(self.tick, self.outcome, self.pedestrian_y, self.pedestrian_speed, self.vehicles.copy())

    def step(self, action):
        scenario = self.scenario
        in_warmup = self.tick < self.warmup_ticks
        pedestrian_start = (self.pedestrian_x, self.pedestrian_y)
        self.pedestrian_speed = self.config["pedestrian"]["speed_mps"] if action == MOVE and not in_warmup else 0.0
        self.pedestrian_y = self.pedestrian_y + self.pedestrian_speed * self.dt
        pedestrian_end = (self.pedestrian_x, self.pedestrian_y)

        vehicle_start_x = self.vehicles[:, X].tolist()
        if scenario["acceleration_bound"] > 0:
            self._accelerate_vehicles()
        self.vehicles[:, X] += self.vehicles[:, SPEED] * self.dt
        self.tick += 1

        while self.spawned < len(scenario["spawn_ticks"]) and scenario["spawn_ticks"][self.spawned] == self.tick:
            stream = scenario["spawn_streams"][self.spawned]
            spawn_x = self.config["vehicle"]["spawn_x"]
            vehicle = [self.spawned, spawn_x, scenario["stream_y"][stream], scenario["vehicle_speed"], stream]
            self.vehicles = np.vstack([self.vehicles, vehicle])
            vehicle_start_x.append(spawn_x)
            self.dynamics.append([random.Random(scenario["dynamics_seeds"][self.spawned]), 0.0, 0])
            self.spawned += 1

        on_road = self.vehicles[:, X] <= self.config["vehicle"]["despawn_x"]
        if not on_road.all():
            self.vehicles = self.vehicles[on_road]
            vehicle_start_x = [x for x, keep in zip(vehicle_start_x, on_road) if keep]
            self.dynamics = [item for item, keep in zip(self.dynamics, on_road) if keep]

        for start_x, vehicle in zip(vehicle_start_x, self.vehicles.tolist()):
            if pedestrian_hits_vehicle(
                pedestrian_start,
                pedestrian_end,
                (start_x, vehicle[Y]),
                (vehicle[X], vehicle[Y]),
                self.vehicle_half_extent,
                self.radius,
            ):
                self.collision_stream = int(vehicle[STREAM])
                break
        if self.collision_stream is not None:
            self.outcome = "collision"
        elif segment_box_entry(pedestrian_start, pedestrian_end, self.goal_box) is not None:
            self.outcome = "success"
        elif self.tick >= self.final_tick:
            self.outcome = "timeout"
        return self.state()

    def _accelerate_vehicles(self):
        """Each vehicle redraws its acceleration at a fixed interval; speed stays within bounds."""
        bound = self.scenario["acceleration_bound"]
        lower, upper = self.config["perturbed_dynamics"]["speed_bounds_mps"]
        interval_ticks = round(self.config["perturbed_dynamics"]["update_interval_s"] / self.dt)
        for row, dynamics in enumerate(self.dynamics):
            rng, acceleration, age = dynamics
            if age % interval_ticks == 0:
                acceleration = rng.uniform(-bound, bound)
            speed = float(self.vehicles[row, SPEED]) + acceleration * self.dt
            self.vehicles[row, SPEED] = min(upper, max(lower, speed))
            dynamics[1], dynamics[2] = acceleration, age + 1


def run_episode(config, scenario, policy):
    """Run one episode with policy(state) -> STOP or MOVE.

    Returns the episode measurements and the list of policy actions.
    Vehicle statistics include the warm-up; waiting time does not.
    """
    simulator = Simulator(config, scenario)
    dt = simulator.dt
    radius = simulator.radius
    conflict_half_height = config["streams"]["conflict_half_extent"][1]
    stream_edges = [(y - conflict_half_height, y + conflict_half_height) for y in scenario["stream_y"]]

    actions = []
    physics_steps = waiting_ticks = action_switches = 0
    previous_action = None
    minimum_separation = float("inf")
    speed_sum = speed_square_sum = acceleration_sum = 0.0
    speed_samples = acceleration_samples = 0
    highest_stream_entered = highest_stream_cleared = -1
    between_stream_ticks = stops_between_streams = 0

    state = simulator.state()
    while state.outcome is None:
        in_warmup = state.tick < simulator.warmup_ticks
        if in_warmup:
            action = STOP
        else:
            action = int(policy(state))
            actions.append(action)
        before, state = state, simulator.step(action)

        physics_steps += 1
        if previous_action is not None and action != previous_action:
            action_switches += 1
        previous_action = action
        if not in_warmup and action == STOP:
            waiting_ticks += 1

        previous_speed = dict(zip(before.vehicles[:, ID].tolist(), before.vehicles[:, SPEED].tolist()))
        pedestrian = (simulator.pedestrian_x, state.pedestrian_y)
        for vehicle in state.vehicles.tolist():
            speed = vehicle[SPEED]
            speed_sum += speed
            speed_square_sum += speed * speed
            speed_samples += 1
            if vehicle[ID] in previous_speed:
                acceleration_sum += abs((speed - previous_speed[vehicle[ID]]) / dt)
                acceleration_samples += 1
            separation = pedestrian_vehicle_separation(
                pedestrian, (vehicle[X], vehicle[Y]), simulator.vehicle_half_extent, radius
            )
            minimum_separation = min(minimum_separation, separation)

        y = state.pedestrian_y
        for stream, (lower_edge, upper_edge) in enumerate(stream_edges):
            if y + radius >= lower_edge:
                highest_stream_entered = max(highest_stream_entered, stream)
            if y - radius > upper_edge:
                highest_stream_cleared = max(highest_stream_cleared, stream)
        if len(stream_edges) == 2 and y - radius > stream_edges[0][1] and y + radius < stream_edges[1][0]:
            between_stream_ticks += 1
            if action == STOP:
                stops_between_streams += 1

    decisions = state.tick - simulator.warmup_ticks
    mean_speed = speed_sum / speed_samples if speed_samples else None
    metrics = {
        "episodic_return": float(config["reward"][state.outcome]),
        "physics_steps": physics_steps,
        "agent_decisions": decisions,
        "outcome": state.outcome,
        "crossing_duration_s": decisions * dt,
        "waiting_time_s": waiting_ticks * dt,
        "minimum_separation_m": None if minimum_separation == float("inf") else minimum_separation,
        "action_switch_count": action_switches,
        "mean_vehicle_speed_mps": mean_speed,
        # E[v^2] - E[v]^2 can round slightly negative; kept for exact reproduction.
        "vehicle_speed_variance_mps2": speed_square_sum / speed_samples - mean_speed**2 if speed_samples else None,
        "mean_absolute_vehicle_acceleration_mps2": (
            acceleration_sum / acceleration_samples if acceleration_samples else None
        ),
        "highest_stream_entered": highest_stream_entered,
        "highest_stream_cleared": highest_stream_cleared,
        "cleared_stream_1": highest_stream_cleared >= 0,
        "cleared_stream_2": highest_stream_cleared >= 1,
        "collision_stream": simulator.collision_stream,
        "time_between_streams_s": between_stream_ticks * dt,
        "stops_between_streams": stops_between_streams,
    }
    return metrics, actions
