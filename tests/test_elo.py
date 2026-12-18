import pandas as pd
import pytest

from tennis_elo.elo import (
    EloRatings,
    SurfaceElo,
    evaluate,
    expected_score,
    run_elo,
    run_surface_elo,
)


def test_equal_ratings_give_fifty_percent():
    assert expected_score(1500, 1500) == pytest.approx(0.5)


def test_400_points_gap_is_about_91_percent():
    assert expected_score(1900, 1500) == pytest.approx(10 / 11)


def test_probabilities_of_both_players_sum_to_one():
    assert expected_score(1620, 1480) + expected_score(1480, 1620) == pytest.approx(1)


def test_update_between_new_players_moves_half_of_k():
    elo = EloRatings(k=32)
    p = elo.update("a", "b")
    assert p == pytest.approx(0.5)
    assert elo.ratings["a"] == pytest.approx(1516)
    assert elo.ratings["b"] == pytest.approx(1484)


def test_update_conserves_total_rating():
    elo = EloRatings()
    for winner, loser in [("a", "b"), ("c", "a"), ("b", "c"), ("a", "c")]:
        elo.update(winner, loser)
    assert sum(elo.ratings.values()) == pytest.approx(3 * 1500)


def test_upset_moves_ratings_more_than_expected_win():
    elo = EloRatings(k=32)
    elo.ratings["strong"], elo.ratings["weak"] = 1700.0, 1500.0
    elo.update("weak", "strong")
    upset_gain = elo.ratings["weak"] - 1500

    elo2 = EloRatings(k=32)
    elo2.ratings["strong"], elo2.ratings["weak"] = 1700.0, 1500.0
    elo2.update("strong", "weak")
    expected_gain = elo2.ratings["strong"] - 1700

    assert upset_gain > expected_gain > 0


def test_run_elo_uses_ratings_from_before_the_match():
    matches = pd.DataFrame({"winner_id": [1, 1], "loser_id": [2, 2]})
    result, elo = run_elo(matches, k=32)
    # First match: both new. Second match: ratings already reflect the first.
    assert result["winner_elo"].tolist() == [1500, 1516]
    assert result["loser_elo"].tolist() == [1500, 1484]
    assert result["p_winner"].iloc[0] == pytest.approx(0.5)
    assert result["p_winner"].iloc[1] > 0.5
    assert elo.ratings[1] > 1516


def test_run_elo_does_not_modify_input():
    matches = pd.DataFrame({"winner_id": [1], "loser_id": [2]})
    run_elo(matches)
    assert list(matches.columns) == ["winner_id", "loser_id"]


def test_evaluate_coin_flip_has_log_loss_ln2():
    scores = evaluate(pd.Series([0.5, 0.5]))
    assert scores["log_loss"] == pytest.approx(0.6931, abs=1e-3)
    assert scores["accuracy"] == pytest.approx(0.5)


def test_evaluate_counts_hits():
    scores = evaluate(pd.Series([0.8, 0.8, 0.3, 0.9]))
    assert scores["accuracy"] == pytest.approx(0.75)
    assert scores["matches"] == 4


def test_surface_weight_zero_is_classic_elo():
    matches = pd.DataFrame(
        {"winner_id": [1, 2, 1], "loser_id": [2, 3, 3], "surface": ["Clay", "Grass", "Hard"]}
    )
    classic, _ = run_elo(matches)
    blended, _ = run_surface_elo(matches, surface_weight=0.0)
    assert blended["p_winner"].tolist() == pytest.approx(classic["p_winner"].tolist())


def test_surface_specialist_is_favoured_on_their_surface_only():
    elo = SurfaceElo(k=32, surface_weight=1.0)
    elo.update("a", "b", "Clay")
    assert elo.win_probability("a", "b", "Clay") > 0.5
    assert elo.win_probability("a", "b", "Grass") == pytest.approx(0.5)


def test_surface_rating_blends_overall_and_surface():
    elo = SurfaceElo(surface_weight=0.25)
    elo.overall.ratings["a"] = 1600.0
    elo.surfaces["Clay"].ratings["a"] = 1800.0
    assert elo.rating("a", "Clay") == pytest.approx(1650)


def test_unknown_surface_uses_and_updates_overall_only():
    elo = SurfaceElo()
    elo.update("a", "b", "Unknown")
    assert elo.rating("a", "Unknown") == elo.overall.ratings["a"] > 1500
    assert "Unknown" not in elo.surfaces


def test_surface_weight_must_be_between_0_and_1():
    with pytest.raises(ValueError):
        SurfaceElo(surface_weight=1.5)
