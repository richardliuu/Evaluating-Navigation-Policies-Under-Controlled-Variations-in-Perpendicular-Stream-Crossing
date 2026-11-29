"""Watch one scenario in a window, record its trace, or replay a recorded trace.

    python scripts/inspect_episode.py --condition H2-D0-S2 --seed 1200           hold space / w / up to MOVE
    python scripts/inspect_episode.py --seed 1000 --policy move --output results/episode.jsonl
    python scripts/inspect_episode.py --replay results/episode.jsonl

Window keys: p pauses, r restarts, escape closes. A trace is a JSON-lines file:
a header naming the scenario, then one line per physics step with the action
and the resulting state. Replaying re-simulates it and checks every state.
"""

import argparse
import json
from pathlib import Path
from time import perf_counter

from crossing2d.rendering import Renderer
from crossing2d.scenarios import condition_scenario, load_config, training_scenario
from crossing2d.simulator import MOVE, STOP, Simulator


def make_simulator(config, condition, seed):
    if condition == "training":
        return Simulator(config, training_scenario(config, seed))
    return Simulator(config, condition_scenario(config, seed, condition))


def state_record(action, state):
    return {
        "action": action,
        "tick": state.tick,
        "outcome": state.outcome,
        "pedestrian_y": state.pedestrian_y,
        "pedestrian_speed": state.pedestrian_speed,
        "vehicles": state.vehicles.tolist(),  # rows of ID, x, y, speed, stream
    }


def record_trace(config, condition, seed, action, path):
    simulator = make_simulator(config, condition, seed)
    lines = [json.dumps({"condition": condition, "seed": seed})]
    while simulator.outcome is None:
        lines.append(json.dumps(state_record(action, simulator.step(action))))
    path.write_text("\n".join(lines) + "\n")
    print(f"{len(lines) - 1} steps, outcome {simulator.outcome}, written to {path}")


def replay_trace(config, path):
    header, *steps = [json.loads(line) for line in path.read_text().splitlines()]
    simulator = make_simulator(config, header["condition"], header["seed"])
    for index, recorded in enumerate(steps):
        if state_record(recorded["action"], simulator.step(recorded["action"])) != recorded:
            raise SystemExit(f"step {index} does not reproduce the recorded state")
    print(f"all {len(steps)} steps reproduced exactly, outcome {simulator.outcome}")


def watch(config, condition, seed, max_fps=60):
    simulator = make_simulator(config, condition, seed)
    renderer = Renderer(config, simulator.scenario["stream_y"])
    dt = config["world"]["timestep_s"]
    pressed_keys = set()
    controls = {"running": True, "paused": False, "restart": False}

    def on_key_press(event):
        if event.key in {" ", "space", "w", "up"}:
            pressed_keys.add(event.key)
        elif event.key == "escape":
            controls["running"] = False
        elif event.key == "r":
            controls["restart"] = True
        elif event.key == "p":
            controls["paused"] = not controls["paused"]

    renderer.figure.canvas.mpl_connect("key_press_event", on_key_press)
    renderer.figure.canvas.mpl_connect("key_release_event", lambda event: pressed_keys.discard(event.key))
    renderer.figure.canvas.mpl_connect("close_event", lambda event: controls.update(running=False))
    renderer.show()

    unsimulated_s = 0.0
    last_frame_time = perf_counter()
    while controls["running"] and renderer.is_open:
        now = perf_counter()
        frame_s = min(now - last_frame_time, 0.1)
        last_frame_time = now
        if controls["restart"]:
            simulator = make_simulator(config, condition, seed)
            unsimulated_s = 0.0
            controls["restart"] = False
        if not controls["paused"] and simulator.outcome is None:
            # Run as many physics steps as fit into the real time since the last frame.
            unsimulated_s += frame_s
            while unsimulated_s >= dt and simulator.outcome is None:
                simulator.step(MOVE if pressed_keys else STOP)
                unsimulated_s -= dt
        renderer.draw(simulator.state(), controls["paused"])
        renderer.process_events(1.0 / max_fps)
    renderer.close()


def main():
    config = load_config()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--condition", choices=["training", *config["conditions"]], default="training")
    parser.add_argument("--seed", type=int, default=0, help="scenario seed")
    parser.add_argument("--policy", choices=("stop", "move"), default="stop", help="constant action for --output")
    parser.add_argument("--output", type=Path, help="record a trace here instead of opening a window")
    parser.add_argument("--replay", type=Path, help="check that a recorded trace reproduces")
    args = parser.parse_args()

    if args.replay is not None:
        replay_trace(config, args.replay)
    elif args.output is not None:
        record_trace(config, args.condition, args.seed, MOVE if args.policy == "move" else STOP, args.output)
    else:
        watch(config, args.condition, args.seed)


if __name__ == "__main__":
    main()
