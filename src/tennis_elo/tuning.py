"""Pick K and the surface weight on past seasons, then judge them on later ones."""

from collections.abc import Iterable

import pandas as pd

from tennis_elo.elo import evaluate, run_surface_elo


def in_period(matches: pd.DataFrame, start: str, end: str) -> pd.Series:
    """True for matches whose tournament started in [start, end)."""
    date = matches["tourney_date"]
    return (date >= start) & (date < end)


def grid_search(
    matches: pd.DataFrame,
    ks: Iterable[float],
    surface_weights: Iterable[float],
    start: str,
    end: str,
) -> pd.DataFrame:
    """Try every (k, surface_weight) pair and score it between start and end.

    Matches from `end` onwards are dropped before replaying, so the choice of
    parameters cannot depend on them. Earlier matches are replayed to warm up
    the ratings. Returns one row per pair, best log-loss first.
    """
    history = matches[matches["tourney_date"] < end]
    window = in_period(history, start, end)
    if not window.any():
        raise ValueError(f"no matches between {start} and {end}")

    rows = []
    for k in ks:
        for weight in surface_weights:
            result, _ = run_surface_elo(history, k=k, surface_weight=weight)
            scores = evaluate(result.loc[window, "p_winner"])
            rows.append({"k": k, "surface_weight": weight, **scores})
    return pd.DataFrame(rows).sort_values("log_loss", ignore_index=True)
