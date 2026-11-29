import pytest

from analyze import summarize


def _row(model_seed, outcome, evaluation_seed=1200):
    return {
        "condition_id": "H2-D0-S1",
        "policy_family": "ppo",
        "training_seed": model_seed,
        "evaluation_seed": evaluation_seed,
        "outcome": outcome,
    }


def test_rates_are_averaged_over_model_seeds_with_sample_sd():
    rows = [_row(1101, "success"), _row(2202, "collision")]
    result = summarize(rows, require_full=False)["table2"][0]
    assert result["success_rate"] == 0.5
    assert result["success_seed_sd"] == pytest.approx(2**-0.5)


def test_duplicate_episodes_are_rejected():
    with pytest.raises(ValueError, match="Duplicate"):
        summarize([_row(1101, "success"), _row(1101, "success")], require_full=False)


def test_subset_is_not_accepted_as_the_full_paper_matrix():
    with pytest.raises(ValueError, match="Incomplete paper matrix"):
        summarize([_row(1101, "success")])
