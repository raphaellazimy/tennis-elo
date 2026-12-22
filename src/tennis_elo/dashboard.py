"""Data behind the Streamlit dashboard. No Streamlit code here, so it can be tested."""

import pandas as pd

from tennis_elo.analysis import ELO_SETTINGS
from tennis_elo.elo import SurfaceElo


def build_ratings(matches: pd.DataFrame) -> tuple[SurfaceElo, pd.DataFrame]:
    """Replay every match and return the final ratings and a player table.

    Uses the surface Elo settings chosen by tune_elo.py. The table is indexed
    by player id, with columns name, matches and last_date.
    """
    k, surface_weight = ELO_SETTINGS["Surface Elo"]
    model = SurfaceElo(k=k, surface_weight=surface_weight)
    for winner, loser, surface in zip(
        matches["winner_id"], matches["loser_id"], matches["surface"]
    ):
        model.update(winner, loser, surface)

    # One row per player and per match, whether they won or lost it.
    appearances = pd.concat(
        matches[[f"{side}_id", f"{side}_name", "tourney_date"]].set_axis(
            ["player_id", "name", "date"], axis=1
        )
        for side in ("winner", "loser")
    )
    players = (
        appearances.sort_values("date")
        .groupby("player_id")
        .agg(name=("name", "last"), matches=("date", "size"), last_date=("date", "max"))
    )
    return model, players


def leaderboard(
    model: SurfaceElo,
    players: pd.DataFrame,
    surface: str | None = None,
    active_days: int = 365,
    min_matches: int = 20,
    top: int = 20,
) -> pd.DataFrame:
    """Best active players, overall (surface=None) or on one surface.

    Ratings of retired players stay frozen, so only players seen during the
    last `active_days` days of the data are listed. `min_matches` hides players
    whose rating rests on too few results.
    """
    cutoff = players["last_date"].max() - pd.Timedelta(days=active_days)
    active = players[(players["last_date"] >= cutoff) & (players["matches"] >= min_matches)]
    if surface is None:
        ratings = [model.overall.ratings[player] for player in active.index]
    else:
        ratings = [model.rating(player, surface) for player in active.index]
    table = active.assign(rating=ratings).sort_values("rating", ascending=False).head(top)
    table = table[["name", "rating", "matches"]].reset_index(drop=True)
    table.index += 1  # rank starts at 1
    return table


def head_to_head(matches: pd.DataFrame, player_a: int, player_b: int) -> tuple[int, int]:
    """Number of matches won by each player against the other."""
    wins_a = (matches["winner_id"] == player_a) & (matches["loser_id"] == player_b)
    wins_b = (matches["winner_id"] == player_b) & (matches["loser_id"] == player_a)
    return int(wins_a.sum()), int(wins_b.sum())
