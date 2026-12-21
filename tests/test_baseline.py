import numpy as np
import pandas as pd
import pytest

from tennis_elo.baseline import (
    difference_features,
    fit_baseline,
    predict_winner,
    training_data,
)


# Age belongs to the player, not to the result of the match.
AGES = {1: 30.0, 2: 25.0, 3: 24.0, 4: 24.0}


def match(winner_id, winner_rank, loser_id, loser_rank):
    return {
        "winner_id": winner_id,
        "winner_rank": winner_rank,
        "winner_rank_points": 10000 / winner_rank,
        "winner_age": AGES[winner_id],
        "loser_id": loser_id,
        "loser_rank": loser_rank,
        "loser_rank_points": 10000 / loser_rank,
        "loser_age": AGES[loser_id],
    }


# The better ranked player usually wins, with a few upsets.
MATCHES = pd.DataFrame(
    [match(1, 5, 2, 50)] * 8 + [match(2, 50, 1, 5)] * 2 + [match(3, 10, 4, 100)] * 5
)


def test_features_are_positive_when_the_winner_is_better_ranked():
    features = difference_features(MATCHES)
    assert features["rank"].iloc[0] == pytest.approx(np.log(10))
    assert features["points"].iloc[0] > 0
    assert features["age"].iloc[0] == 5


def test_missing_values_do_not_produce_nan():
    missing = MATCHES.head(1).copy()
    missing[["winner_rank", "winner_rank_points", "winner_age"]] = np.nan
    features = difference_features(missing)
    assert not features.isna().any().any()
    assert features["rank"].iloc[0] < 0  # unranked is worse than number 50
    assert features["age"].iloc[0] == 0


def test_training_labels_follow_the_player_with_the_smaller_id():
    features, labels = training_data(MATCHES)
    assert labels.iloc[0] == 1
    assert labels.iloc[8] == 0
    # Both rows are the same pairing, so player A has the same features.
    assert features["rank"].iloc[0] == pytest.approx(features["rank"].iloc[8])


def test_model_favours_the_better_ranked_player():
    model = fit_baseline(MATCHES)
    p = predict_winner(model, MATCHES)
    assert p.iloc[0] > 0.5
    assert p.iloc[8] < 0.5


def test_swapping_the_players_gives_the_complement():
    model = fit_baseline(MATCHES)
    p_first = predict_winner(model, pd.DataFrame([match(1, 5, 2, 50)]))
    p_second = predict_winner(model, pd.DataFrame([match(2, 50, 1, 5)]))
    assert p_first.iloc[0] + p_second.iloc[0] == pytest.approx(1.0)
