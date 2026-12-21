"""Calibration: when a model says 70%, does that player win 70% of the time?"""

import pandas as pd

# Edges of the confidence bins. A favourite has at least a 50% chance.
BINS = [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def calibration_table(p_winner: pd.Series) -> pd.DataFrame:
    """Group matches by the model's confidence in its favourite.

    p_winner is the probability given to the real winner. For each match the
    favourite is the player with probability above 50%, so their confidence is
    max(p, 1 - p) and they won if p > 0.5. A 50/50 match counts as half a win.

    Returns one row per non-empty bin: matches, predicted (mean confidence)
    and observed (share of matches the favourite won).
    """
    confidence = p_winner.where(p_winner >= 0.5, 1 - p_winner)
    favourite_won = (p_winner > 0.5) + 0.5 * (p_winner == 0.5)
    frame = pd.DataFrame(
        {
            "bin": pd.cut(confidence, BINS, include_lowest=True),
            "predicted": confidence,
            "observed": favourite_won,
        }
    )
    return (
        frame.groupby("bin", observed=True)
        .agg(
            matches=("predicted", "size"),
            predicted=("predicted", "mean"),
            observed=("observed", "mean"),
        )
        .reset_index()
    )


def expected_calibration_error(p_winner: pd.Series) -> float:
    """Average gap between predicted and observed, weighted by bin size.

    0 means perfectly calibrated (at the resolution of the bins).
    """
    table = calibration_table(p_winner)
    gaps = (table["predicted"] - table["observed"]).abs()
    return float((gaps * table["matches"]).sum() / table["matches"].sum())
