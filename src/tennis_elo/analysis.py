"""Tables behind the analysis notebook: predictions, rating histories, errors."""

import math

import pandas as pd

from tennis_elo.baseline import fit_baseline, predict_winner
from tennis_elo.elo import EloRatings, evaluate, run_surface_elo
from tennis_elo.tuning import in_period

# Same split as tune_elo.py: fit or tune on the past, test on later seasons.
TRAIN_START, TEST_START, TEST_END = "2002-01-01", "2019-01-01", "2026-01-01"
# (K, surface_weight) chosen by tune_elo.py on 2002-2018.
ELO_SETTINGS = {"Classic Elo": (24, 0.0), "Surface Elo": (40, 0.5)}


def model_predictions(matches: pd.DataFrame) -> pd.DataFrame:
    """Winner probability given by each model to every 2019-2025 match.

    One column per model, indexed like the test rows of `matches`.
    """
    test_rows = in_period(matches, TEST_START, TEST_END)
    baseline = fit_baseline(matches[in_period(matches, TRAIN_START, TEST_START)])
    predictions = {"Logistic regression": predict_winner(baseline, matches[test_rows])}
    for name, (k, weight) in ELO_SETTINGS.items():
        result, _ = run_surface_elo(matches, k=k, surface_weight=weight)
        predictions[name] = result.loc[test_rows, "p_winner"]
    return pd.DataFrame(predictions)


def rating_history(matches: pd.DataFrame, players: list[str], k: float) -> pd.DataFrame:
    """Classic Elo rating of the chosen players after each of their matches.

    Players are given by name. Returns columns player, date and rating.
    """
    elo = EloRatings(k=k)
    wanted = set(players)
    rows = []
    columns = zip(
        matches["tourney_date"],
        matches["winner_id"],
        matches["winner_name"],
        matches["loser_id"],
        matches["loser_name"],
    )
    for date, winner_id, winner_name, loser_id, loser_name in columns:
        elo.update(winner_id, loser_id)
        for player_id, name in ((winner_id, winner_name), (loser_id, loser_name)):
            if name in wanted:
                rows.append({"player": name, "date": date, "rating": elo.ratings[player_id]})
    return pd.DataFrame(rows, columns=["player", "date", "rating"])


def log_loss_by_year(dates: pd.Series, predictions: pd.DataFrame) -> pd.DataFrame:
    """Log-loss of each model (column of `predictions`) for every season."""
    years = dates.loc[predictions.index].dt.year.rename("year")
    return predictions.groupby(years).agg(lambda p_winner: evaluate(p_winner)["log_loss"])


def biggest_upsets(matches: pd.DataFrame, p_winner: pd.Series, count: int = 10) -> pd.DataFrame:
    """Matches whose winner was given the lowest probability."""
    worst = p_winner.nsmallest(count)
    columns = ["tourney_date", "tourney_name", "surface", "winner_name", "loser_name", "score"]
    table = matches.loc[worst.index, columns].copy()
    table["p_winner"] = worst
    table["surprise"] = [-math.log(max(p, 1e-15)) for p in worst]
    return table.reset_index(drop=True)
