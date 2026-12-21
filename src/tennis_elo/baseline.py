"""Logistic regression baseline: predict a match from what is known before it.

Unlike Elo, this model does not look at past results. It only reads the two
players' official ranking, ranking points and age.
"""

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

FEATURES = ["rank", "points", "age"]
# Players without a ranking are treated as very far down the list.
UNRANKED = 2000


def difference_features(matches: pd.DataFrame) -> pd.DataFrame:
    """Winner-minus-loser differences, one row per match.

    Ranks and points are compared on a log scale: the gap between world number 1
    and number 11 matters much more than between number 101 and number 111.
    Positive values favour the winner for `rank` and `points`.
    """
    winner_rank = matches["winner_rank"].fillna(UNRANKED)
    loser_rank = matches["loser_rank"].fillna(UNRANKED)
    winner_points = matches["winner_rank_points"].fillna(0)
    loser_points = matches["loser_rank_points"].fillna(0)
    return pd.DataFrame(
        {
            # A smaller rank is better, hence loser minus winner.
            "rank": np.log(loser_rank) - np.log(winner_rank),
            "points": np.log1p(winner_points) - np.log1p(loser_points),
            # A missing age gives no information: the difference is 0.
            "age": (matches["winner_age"] - matches["loser_age"]).fillna(0),
        },
        index=matches.index,
    )


def training_data(matches: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    """Features and labels seen from "player A", the one with the smaller id.

    Seen from the winner, every label would be 1 and there would be nothing to
    learn. Choosing player A by id does not depend on who won.
    """
    a_won = matches["winner_id"] < matches["loser_id"]
    sign = np.where(a_won, 1.0, -1.0)
    return difference_features(matches).mul(sign, axis=0), a_won.astype(int)


def fit_baseline(matches: pd.DataFrame) -> LogisticRegression:
    """Fit the logistic regression on the given (training) matches.

    No intercept: swapping the two players must give the probability 1 - p.
    """
    features, labels = training_data(matches)
    return LogisticRegression(fit_intercept=False).fit(features, labels)


def predict_winner(model: LogisticRegression, matches: pd.DataFrame) -> pd.Series:
    """Probability the model gave to the player who actually won each match."""
    probabilities = model.predict_proba(difference_features(matches))[:, 1]
    return pd.Series(probabilities, index=matches.index, name="p_winner")
