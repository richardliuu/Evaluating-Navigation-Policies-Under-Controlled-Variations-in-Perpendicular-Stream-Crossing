"""Predictive Gap controller and the PPO observation. A policy maps a State to STOP or MOVE."""

import numpy as np

from crossing2d.simulator import ID, MOVE, SPEED, STOP, STREAM, X

VEHICLE_SLOTS = 4  # PPO and Predictive Gap both see at most four vehicles
OBSERVATION_SIZE = 3 + 4 * VEHICLE_SLOTS


def nearest_arrivals(vehicles, config):
    """The (up to) four vehicles that reach the conflict region soonest at their current speed.

    Vehicles already past the conflict region sort last; ties go to the lower vehicle ID.
    """
    conflict_x = config["streams"]["conflict_x"]
    arrival_time = np.where(vehicles[:, X] > conflict_x, np.inf, (conflict_x - vehicles[:, X]) / vehicles[:, SPEED])
    order = np.lexsort((vehicles[:, ID], arrival_time))
    return vehicles[order[:VEHICLE_SLOTS]]


def ppo_observation(state, config):
    """19 values in [-1, 1]: three for the pedestrian, then four per vehicle slot.

    Pedestrian: progress toward the goal, speed / walking speed, is-moving flag.
    Vehicle slot: present flag, x relative to the conflict region, speed, stream index.
    Unused slots are zero.
    """
    start_y = config["pedestrian"]["start"][1]
    goal_y = config["goal"]["center"][1]
    conflict_x = config["streams"]["conflict_x"]
    x_scale = max(
        abs(config["world"]["road_min"][0] - conflict_x), abs(config["world"]["road_max"][0] - conflict_x), 1.0
    )

    observation = np.zeros(OBSERVATION_SIZE)
    observation[0] = (state.pedestrian_y - start_y) / (goal_y - start_y)
    observation[1] = state.pedestrian_speed / config["pedestrian"]["speed_mps"]
    observation[2] = 1.0 if state.pedestrian_speed > 0.0 else 0.0
    vehicles = nearest_arrivals(state.vehicles, config)
    slots = observation[3 : 3 + 4 * len(vehicles)].reshape(-1, 4)
    slots[:, 0] = 1.0
    slots[:, 1] = (vehicles[:, X] - conflict_x) / x_scale
    slots[:, 2] = vehicles[:, SPEED] / config["vehicle"]["reference_speed_mps"]
    slots[:, 3] = vehicles[:, STREAM]
    return np.clip(observation, -1.0, 1.0).astype(np.float32)


def ppo_action(model, state, config):
    action, _ = model.predict(ppo_observation(state, config), deterministic=True)
    return int(action)


def predictive_gap_action(state, config, stream_y):
    """STOP if walking now would put the pedestrian in a conflict region together with a vehicle.

    For every stream not yet passed, the pedestrian's occupancy interval of that
    stream's conflict region is predicted at walking speed, and each selected
    vehicle's interval at its current speed. Overlapping intervals mean STOP.
    Once inside a conflict region the pedestrian keeps moving.
    """
    radius = config["pedestrian"]["radius_m"]
    walking_speed = config["pedestrian"]["speed_mps"]
    conflict_x = config["streams"]["conflict_x"]
    conflict_half_width, conflict_half_height = config["streams"]["conflict_half_extent"]
    vehicle_half_length = config["vehicle"]["half_extent"][0]
    y = state.pedestrian_y

    pedestrian_intervals = {}  # stream -> (enter time, exit time), for streams still ahead
    for stream, center in enumerate(stream_y):
        if abs(y - center) <= conflict_half_height + radius:
            return MOVE
        lower, upper = center - conflict_half_height - radius, center + conflict_half_height + radius
        if y < upper:
            pedestrian_intervals[stream] = (
                max(0.0, (lower - y) / walking_speed),
                max(0.0, (upper - y) / walking_speed),
            )

    for vehicle in nearest_arrivals(state.vehicles, config).tolist():
        if int(vehicle[STREAM]) not in pedestrian_intervals:
            continue
        enter, leave = pedestrian_intervals[int(vehicle[STREAM])]
        vehicle_enter = (conflict_x - conflict_half_width - vehicle_half_length - vehicle[X]) / vehicle[SPEED]
        vehicle_leave = (conflict_x + conflict_half_width + vehicle_half_length - vehicle[X]) / vehicle[SPEED]
        if vehicle_leave >= 0 and max(enter, max(0.0, vehicle_enter)) <= min(leave, max(0.0, vehicle_leave)):
            return STOP
    return MOVE
