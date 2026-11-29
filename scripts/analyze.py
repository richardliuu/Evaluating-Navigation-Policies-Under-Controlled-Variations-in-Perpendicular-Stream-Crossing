"""Build the paper's outcome table and figures from evaluate.py output.

    python scripts/analyze.py --input-dir results/my_paper_run --output-dir results/my_paper_analysis

Writes table2.csv (rates per condition and policy, averaged over model seeds),
per_seed.csv, figure2.csv/.png/.pdf (change in success from the reference
condition) and figure3.csv/.png/.pdf (outcomes per training seed, pooled over
conditions). Rates are fractions and are not rounded. The input must hold the
complete paper matrix of 18,000 test episodes.
"""

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

CONDITIONS = ("H1-D0-S1", "H2-D0-S1", "H3-D0-S1", "H2-D1-S1", "H2-D0-S2")
REFERENCE_CONDITION = "H2-D0-S1"
MODEL_SEEDS = (1101, 2202, 3303, 4404, 5505)
FAMILIES = ("always_move", "predictive_gap", "ppo", "adapted_sarl")
LEARNED = ("ppo", "adapted_sarl")
OUTCOMES = ("success", "collision", "timeout")
TEST_SEEDS = range(1200, 1500)


def outcome_rates(episodes):
    return {
        f"{outcome}_rate": sum(row["outcome"] == outcome for row in episodes) / len(episodes) for outcome in OUTCOMES
    }


def summarize(rows, require_full=True):
    """Aggregate episode rows into the tables behind Table 2, Figure 2 and Figure 3.

    Learned policies are first summarized per model seed and then averaged over
    seeds with equal weight; the two baselines have a single instance.
    require_full insists on the complete paper matrix of 18,000 episodes.
    """
    episodes = defaultdict(list)  # (condition, family, model seed) -> rows
    seen = set()
    for row in rows:
        model_seed = int(row["training_seed"]) if row["training_seed"] != "" else None
        key = (row["condition_id"], row["policy_family"], model_seed, int(row["evaluation_seed"]))
        if key in seen:
            raise ValueError(f"Duplicate episode: {key}")
        seen.add(key)
        episodes[key[:3]].append(row)
    if require_full:
        expected = {
            (condition, family, model_seed, seed)
            for condition in CONDITIONS
            for family in FAMILIES
            for model_seed in (MODEL_SEEDS if family in LEARNED else (None,))
            for seed in TEST_SEEDS
        }
        if seen != expected:
            raise ValueError(f"Incomplete paper matrix: {len(seen)} episodes; expected {len(expected)}")

    per_seed = []
    by_family = defaultdict(list)  # (condition, family) -> per-seed summaries
    pooled = defaultdict(list)  # (family, model seed) -> rows of all conditions
    for (condition, family, model_seed), group in sorted(episodes.items(), key=lambda item: str(item[0])):
        summary = {"condition_id": condition, "policy_family": family, "training_seed": model_seed}
        summary.update(episodes=len(group), **outcome_rates(group))
        per_seed.append(summary)
        by_family[(condition, family)].append(summary)
        if model_seed is not None:
            pooled[(family, model_seed)].extend(group)

    table = []
    for (condition, family), summaries in sorted(by_family.items()):
        row = {"condition_id": condition, "policy_family": family, "model_instances": len(summaries)}
        for outcome in OUTCOMES:
            rates = [summary[f"{outcome}_rate"] for summary in summaries]
            row[f"{outcome}_rate"] = statistics.mean(rates)
            row[f"{outcome}_seed_sd"] = statistics.stdev(rates) if len(rates) > 1 else None
            row[f"{outcome}_seed_min"] = min(rates)
            row[f"{outcome}_seed_max"] = max(rates)
        table.append(row)

    reference = {
        row["policy_family"]: row["success_rate"] for row in table if row["condition_id"] == REFERENCE_CONDITION
    }
    shifts = [
        {
            "condition_id": row["condition_id"],
            "policy_family": row["policy_family"],
            "reference_success_rate": reference[row["policy_family"]],
            "success_rate": row["success_rate"],
            "success_change_percentage_points": 100 * (row["success_rate"] - reference[row["policy_family"]]),
        }
        for row in table
        if row["condition_id"] != REFERENCE_CONDITION and row["policy_family"] in reference
    ]
    seed_outcomes = [
        {"policy_family": family, "training_seed": model_seed, "episodes": len(group), **outcome_rates(group)}
        for (family, model_seed), group in sorted(pooled.items())
    ]
    return {"table2": table, "per_seed": per_seed, "figure2": shifts, "figure3": seed_outcomes}


def plot_figure2(shifts, output_dir):
    """Success rate in the reference condition (open circle) and each shifted condition (filled)."""
    figure, axes = plt.subplots(2, 2, figsize=(10, 6), constrained_layout=True)
    for axis, condition in zip(axes.flat, [c for c in CONDITIONS if c != REFERENCE_CONDITION]):
        for index, family in enumerate(FAMILIES):
            matches = [row for row in shifts if row["condition_id"] == condition and row["policy_family"] == family]
            if not matches:
                continue
            row = matches[0]
            reference, shifted = 100 * row["reference_success_rate"], 100 * row["success_rate"]
            axis.plot([reference, shifted], [index, index], color="0.5")
            axis.scatter(reference, index, facecolors="white", edgecolors="black", zorder=3)
            axis.scatter(shifted, index, color="black", zorder=3)
            change = f"{row['success_change_percentage_points']:+.1f}"
            axis.text(1.04, index, change, transform=axis.get_yaxis_transform(), va="center")
        axis.set(
            title=condition,
            xlabel="Success (%)",
            xlim=(-2, 102),
            xticks=(0, 25, 50, 75, 100),
            yticks=range(4),
            yticklabels=("AM", "PG", "PPO", "SARL"),
        )
        axis.invert_yaxis()
    figure.suptitle("Policy robustness")
    figure.savefig(output_dir / "figure2.png", dpi=200)
    figure.savefig(output_dir / "figure2.pdf")
    plt.close(figure)


def plot_figure3(seed_outcomes, output_dir):
    """Stacked outcome shares per training seed, pooled over the conditions."""
    figure, axes = plt.subplots(1, 2, figsize=(10, 4), constrained_layout=True)
    for axis, family in zip(axes, LEARNED):
        rows = [row for row in seed_outcomes if row["policy_family"] == family]
        bottom = np.zeros(len(rows))
        for outcome, color in (("success", "#009E73"), ("collision", "#D55E00"), ("timeout", "#999999")):
            rates = np.array([100 * row[f"{outcome}_rate"] for row in rows])
            axis.bar([str(row["training_seed"]) for row in rows], rates, bottom=bottom, color=color, label=outcome)
            bottom += rates
        axis.set(title=family, xlabel="Training seed", ylabel="Outcome (%)", ylim=(0, 100))
    figure.legend(*axes[0].get_legend_handles_labels(), loc="outside lower center", ncol=3)
    figure.savefig(output_dir / "figure3.png", dpi=200)
    figure.savefig(output_dir / "figure3.pdf")
    plt.close(figure)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input-dir", type=Path, action="append", required=True, help="repeat to combine runs")
    parser.add_argument("--output-dir", type=Path, required=True, help="must not exist yet")
    args = parser.parse_args()

    rows = []
    for directory in args.input_dir:
        with (directory / "episodes.csv").open(newline="", encoding="utf-8") as file:
            rows.extend(csv.DictReader(file))
    tables = summarize(rows)

    args.output_dir.mkdir(parents=True)
    for name, records in tables.items():
        if records:
            with (args.output_dir / f"{name}.csv").open("w", newline="", encoding="utf-8") as file:
                writer = csv.DictWriter(file, fieldnames=list(records[0]))
                writer.writeheader()
                writer.writerows(records)
    plot_figure2(tables["figure2"], args.output_dir)
    plot_figure3(tables["figure3"], args.output_dir)
    print(f"{len(rows)} episodes analyzed; tables and figures written to {args.output_dir}")


if __name__ == "__main__":
    main()
