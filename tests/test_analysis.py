import math

import pandas as pd
import pytest

from tennis_elo.analysis import biggest_upsets, log_loss_by_year, rating_history


def make_matches(rows):
    """rows: (date, winner_id, loser_id), with names built from the ids."""
    frame = pd.DataFrame(rows, columns=["tourney_date", "winner_id", "loser_id"])
    frame["tourney_date"] = pd.to_datetime(frame["tourney_date"])
    frame["winner_name"] = "P" + frame["winner_id"].astype(str)
    frame["loser_name"] = "P" + frame["loser_id"].astype(str)
    frame["tourney_name"], frame["surface"], frame["score"] = "Open", "Hard", "6-0 6-0"
    return frame


def test_history_records_the_rating_after_each_match():
    matches = make_matches([("2020-01-01", 1, 2), ("2020-02-01", 2, 3)])
    history = rating_history(matches, ["P1", "P2"], k=32)
    assert history["player"].tolist() == ["P1", "P2", "P2"]
    assert history["rating"].iloc[0] == pytest.approx(1516)
    assert history["rating"].iloc[1] == pytest.approx(1484)
    assert history["rating"].iloc[2] > 1484


def test_history_of_an_unknown_player_is_empty():
    history = rating_history(make_matches([("2020-01-01", 1, 2)]), ["Nobody"], k=32)
    assert history.empty


def test_log_loss_is_computed_season_by_season():
    dates = pd.to_datetime(pd.Series(["2019-01-01", "2020-01-01", "2020-06-01"]))
    predictions = pd.DataFrame({"model": [0.5, 0.8, 0.8]})
    table = log_loss_by_year(dates, predictions)
    assert table.loc[2019, "model"] == pytest.approx(math.log(2))
    assert table.loc[2020, "model"] == pytest.approx(-math.log(0.8))


def test_biggest_upsets_puts_the_least_expected_winner_first():
    matches = make_matches([("2020-01-01", 1, 2), ("2020-01-02", 3, 4), ("2020-01-03", 5, 6)])
    upsets = biggest_upsets(matches, pd.Series([0.6, 0.1, 0.3]), count=2)
    assert upsets["winner_name"].tolist() == ["P3", "P5"]
