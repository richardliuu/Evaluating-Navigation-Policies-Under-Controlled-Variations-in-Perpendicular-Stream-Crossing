"""Choose the training step whose checkpoints are used for final evaluation.

    python scripts/select_checkpoints.py --family sarl --runs-dir results/my_sarl --output results/my_sarl_selection.json

--runs-dir holds one model_seed_<seed> directory per model seed, as written by
train.py. Only validation episodes are read. One step is shared by all model
seeds: among steps within the collision limits, take the highest mean
validation success rate (ties: fewer collisions, fewer timeouts, shorter
waiting time of successful episodes, earlier step).

--no-collision-limits ranks every step the same way without the collision
limits. The published checkpoints (PPO 819,200, SARL 716,800) were chosen this
way: no PPO step met the limits (see README.md).
"""

import argparse
import csv
import json
import statistics
from pathlib import Path

from crossing2d.scenarios import load_config


def read_rows(path):
    with open(path, newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def rate(rows, outcome):
    return sum(row["outcome"] == outcome for row in rows) / len(rows)


def summarize_step(step, run_dirs, limits):
    rows_by_seed = {
        seed: read_rows(run_dir / "validation" / f"step_{step:07d}" / "episodes.csv")
        for seed, run_dir in run_dirs.items()
    }
    success_rates = {str(seed): rate(rows, "success") for seed, rows in rows_by_seed.items()}
    collision_rates = {str(seed): rate(rows, "collision") for seed, rows in rows_by_seed.items()}
    all_rows = [row for rows in rows_by_seed.values() for row in rows]
    successes = [row for row in all_rows if row["outcome"] == "success"]
    return {
        "step": step,
        "mean_success_rate": statistics.mean(success_rates.values()),
        "median_success_rate": statistics.median(success_rates.values()),
        "aggregate_collision_rate": rate(all_rows, "collision"),
        "aggregate_timeout_rate": rate(all_rows, "timeout"),
        "max_individual_collision_rate": max(collision_rates.values()),
        "mean_success_waiting_time_s": (
            statistics.mean(float(row["waiting_time_s"]) for row in successes) if successes else None
        ),
        "success_rate_by_model_seed": success_rates,
        "collision_rate_by_model_seed": collision_rates,
        "safety_eligible": (
            rate(all_rows, "collision") <= limits["max_collision_rate"]
            and max(collision_rates.values()) <= limits["max_seed_collision_rate"]
        ),
    }


def select_step(config, runs_dir, collision_limits=True):
    """Summarize every step shared by all model seeds and pick the best eligible one (or None)."""
    run_dirs = {seed: runs_dir / f"model_seed_{seed}" for seed in config["seeds"]["model"]}
    steps_per_run = [
        {int(path.name.removeprefix("step_")) for path in (run_dir / "validation").glob("step_*")}
        for run_dir in run_dirs.values()
    ]
    summaries = [
        summarize_step(step, run_dirs, config["checkpoint_selection"])
        for step in sorted(set.intersection(*steps_per_run))
    ]
    eligible = [summary for summary in summaries if summary["safety_eligible"] or not collision_limits]
    if not eligible:
        return None, summaries
    waiting = "mean_success_waiting_time_s"
    best = max(
        eligible,
        key=lambda item: (
            item["mean_success_rate"],
            -item["aggregate_collision_rate"],
            -item["aggregate_timeout_rate"],
            -(item[waiting] if item[waiting] is not None else float("inf")),
            -item["step"],
        ),
    )
    return best, summaries


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--family", choices=("ppo", "sarl"), required=True)
    parser.add_argument("--runs-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--no-collision-limits",
        action="store_true",
        help="rank all steps by mean success, ignoring the collision limits (the rule used for the paper)",
    )
    args = parser.parse_args()

    config = load_config()
    best, summaries = select_step(config, args.runs_dir, collision_limits=not args.no_collision_limits)
    decision = {
        "family": args.family,
        "rule": "highest_mean_success" if args.no_collision_limits else "highest_mean_success_within_collision_limits",
        "selected_step": best["step"] if best else None,
        "steps": summaries,
    }
    args.output.write_text(json.dumps(decision, indent=2) + "\n")
    print(json.dumps({key: value for key, value in decision.items() if key != "steps"}, indent=2))


if __name__ == "__main__":
    main()
