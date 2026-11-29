"""Traffic schedules. A scenario seed fully determines when each vehicle spawns.

A scenario is a dict:
    stream_y           center line of each traffic stream
    spawn_ticks        physics tick at which each vehicle appears (sorted)
    spawn_streams      stream index of each vehicle
    vehicle_speed      spawn speed shared by all vehicles of the episode (m/s)
    acceleration_bound 0 for constant speed, otherwise the +/- acceleration range (m/s^2)
    dynamics_seeds     per-vehicle seed for its acceleration draws
A vehicle's ID is its position in this spawn order.
"""

import hashlib
import random
from pathlib import Path

try:
    import tomllib
except ModuleNotFoundError:  # Python 3.10
    import tomli as tomllib

CONFIG_PATH = Path(__file__).resolve().parents[2] / "configs" / "experiment.toml"
INSTALL_HINT = (
    "crossing2d reads configs/ and third_party/ from the repository, so it must run from a clone "
    "installed in editable mode (pip install -e .)"
)


def load_config(path=CONFIG_PATH):
    """Read configs/experiment.toml and add the derived tick counts and half sizes."""
    if not Path(path).is_file():
        raise FileNotFoundError(f"Configuration file not found: {path}. {INSTALL_HINT}.")
    with open(path, "rb") as file:
        config = tomllib.load(file)
    dt = config["world"]["timestep_s"]
    config["episode"]["warmup_ticks"] = round(config["episode"]["warmup_s"] / dt)
    config["episode"]["horizon_ticks"] = round(config["episode"]["horizon_s"] / dt)
    config["vehicle"]["half_extent"] = tuple(size * 0.5 for size in config["vehicle"]["size_m"])
    config["streams"]["conflict_half_extent"] = tuple(size * 0.5 for size in config["streams"]["conflict_size_m"])
    config["goal"]["half_extent"] = tuple(size * 0.5 for size in config["goal"]["size_m"])
    return config


def scenario_seeds(config, split):
    first, last = config["seeds"][split]
    return list(range(first, last + 1))


def training_scenario(config, seed):
    """Nominal single-stream traffic used for training and checkpoint validation.

    One speed is drawn for the episode; headways are drawn between consecutive spawns.
    """
    dt = config["world"]["timestep_s"]
    final_tick = config["episode"]["warmup_ticks"] + config["episode"]["horizon_ticks"]
    rng = random.Random(seed)
    speed = rng.uniform(*config["traffic"]["vehicle_speed_mps_range"])
    spawn_ticks = []
    tick = max(1, round(rng.uniform(*config["traffic"]["first_vehicle_s_range"]) / dt))
    while tick < final_tick:
        spawn_ticks.append(tick)
        tick += max(1, round(rng.uniform(*config["training_traffic"]["headway_s_range"]) / dt))
    return {
        "stream_y": config["streams"]["y"][:1],
        "spawn_ticks": spawn_ticks,
        "spawn_streams": [0] * len(spawn_ticks),
        "vehicle_speed": speed,
        "acceleration_bound": 0.0,
        "dynamics_seeds": [0] * len(spawn_ticks),
    }


def condition_scenario(config, seed, condition):
    """Traffic for one evaluation condition (paper Table 1).

    Here headway is the time between consecutive arrivals at the conflict
    region, so spawns are scheduled backwards from the arrival times. The
    speed, each stream's first arrival, each stream's headways and each
    vehicle's accelerations use separate random streams derived from the seed,
    so the same seed gives matched traffic across conditions.
    """
    settings = config["conditions"][condition]
    dt = config["world"]["timestep_s"]
    final_tick = config["episode"]["warmup_ticks"] + config["episode"]["horizon_ticks"]
    lower, upper = settings["headway_s_range"]
    speed = random.Random(_derived_seed(seed, "vehicle_speed", 0)).uniform(
        *config["traffic"]["vehicle_speed_mps_range"]
    )
    conflict_entry_x = (
        config["streams"]["conflict_x"]
        - config["streams"]["conflict_half_extent"][0]
        - config["vehicle"]["half_extent"][0]
    )
    travel_ticks = round(((conflict_entry_x - config["vehicle"]["spawn_x"]) / speed) / dt)

    spawns = []  # (spawn tick, stream, dynamics seed)
    for stream in range(settings["streams"]):
        first_vehicle_rng = random.Random(_derived_seed(seed, "stream_phase", stream))
        headway_rng = random.Random(_derived_seed(seed, "stream_headway", stream))
        arrival_tick = round(first_vehicle_rng.uniform(*config["traffic"]["first_vehicle_s_range"]) / dt) + travel_ticks
        vehicles_in_stream = 0
        while arrival_tick - travel_ticks < final_tick:
            spawn_tick = arrival_tick - travel_ticks
            if spawn_tick > 0:
                spawns.append((spawn_tick, stream, _derived_seed(seed, "stream_dynamics", stream, vehicles_in_stream)))
                vehicles_in_stream += 1
            arrival_tick += max(1, round((lower + headway_rng.random() * (upper - lower)) / dt))
    spawns.sort(key=lambda spawn: (spawn[0], spawn[1]))
    return {
        "stream_y": config["streams"]["y"][: settings["streams"]],
        "spawn_ticks": [spawn[0] for spawn in spawns],
        "spawn_streams": [spawn[1] for spawn in spawns],
        "vehicle_speed": speed,
        "acceleration_bound": settings["acceleration_mps2"],
        "dynamics_seeds": [spawn[2] for spawn in spawns],
    }


def _derived_seed(seed, component, stream, index=0):
    # The "hds-v0" prefix is part of the published seed derivation; changing it changes all traffic.
    payload = f"hds-v0|{seed}|{component}|{stream}|{index}".encode()
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")
