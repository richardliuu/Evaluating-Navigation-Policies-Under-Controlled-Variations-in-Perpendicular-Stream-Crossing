from itertools import islice

from crossing2d.scenarios import load_config, scenario_seeds
from select_checkpoints import select_step
from train import training_seed_order


def test_scenario_splits_are_disjoint():
    config = load_config()
    train, validation, test = (set(scenario_seeds(config, split)) for split in ("train", "validation", "test"))
    assert (len(train), len(validation), len(test)) == (1000, 200, 300)
    assert not (train & validation or train & test or validation & test)


def test_training_visits_every_training_scenario_once_per_pass_in_a_fixed_order():
    config = load_config()
    first_pass = list(islice(training_seed_order(config, 1101), 1000))
    assert first_pass == list(islice(training_seed_order(config, 1101), 1000))
    assert first_pass != list(islice(training_seed_order(config, 2202), 1000))
    assert sorted(first_pass) == scenario_seeds(config, "train")


def test_selection_prefers_success_but_rejects_steps_with_too_many_collisions(tmp_path):
    config = load_config()
    outcomes_by_step = {
        100: ("timeout", "timeout"),
        200: ("success", "timeout"),
        300: ("success", "collision"),  # 50% collisions: not eligible
    }
    for model_seed in config["seeds"]["model"]:
        for step, outcomes in outcomes_by_step.items():
            directory = tmp_path / f"model_seed_{model_seed}" / "validation" / f"step_{step:07d}"
            directory.mkdir(parents=True)
            rows = "".join(f"{seed},{outcome},1.0\n" for seed, outcome in zip((1000, 1001), outcomes))
            (directory / "episodes.csv").write_text("seed,outcome,waiting_time_s\n" + rows)

    best, summaries = select_step(config, tmp_path)
    assert best["step"] == 200
    assert [summary["safety_eligible"] for summary in summaries] == [True, True, False]


def write_validation(runs_dir, config, outcomes_by_step):
    for model_seed in config["seeds"]["model"]:
        for step, outcomes in outcomes_by_step.items():
            directory = runs_dir / f"model_seed_{model_seed}" / "validation" / f"step_{step:07d}"
            directory.mkdir(parents=True, exist_ok=True)
            rows = "".join(f"{1000 + index},{outcome},1.0\n" for index, outcome in enumerate(outcomes))
            (directory / "episodes.csv").write_text("seed,outcome,waiting_time_s\n" + rows)


def test_selection_without_collision_limits_takes_the_highest_mean_success(tmp_path):
    config = load_config()
    write_validation(
        tmp_path,
        config,
        {
            200: ("success", "timeout", "timeout"),
            300: ("success", "success", "collision"),  # higher success, but 33% collisions
        },
    )
    assert select_step(config, tmp_path)[0]["step"] == 200
    assert select_step(config, tmp_path, collision_limits=False)[0]["step"] == 300

    write_validation(tmp_path, config, {200: ("collision", "timeout", "timeout")})  # now no step is eligible
    assert select_step(config, tmp_path)[0] is None
    assert select_step(config, tmp_path, collision_limits=False)[0]["step"] == 300
