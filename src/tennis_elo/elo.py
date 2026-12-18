"""Elo ratings, overall and per surface, updated after every match."""

import math
from collections import defaultdict

import pandas as pd

INITIAL_RATING = 1500.0
DEFAULT_K = 32.0
# A 400-point gap means the stronger player wins about 10 times out of 11.
SCALE = 400.0


def expected_score(rating_a: float, rating_b: float) -> float:
    """Probability that a player rated rating_a beats a player rated rating_b."""
    return 1.0 / (1.0 + 10 ** ((rating_b - rating_a) / SCALE))


class EloRatings:
    """Keeps the current rating of every player seen so far."""

    def __init__(self, k: float = DEFAULT_K, initial: float = INITIAL_RATING):
        self.k = k
        # Unknown players start at `initial`.
        self.ratings = defaultdict(lambda: initial)

    def win_probability(self, player_a, player_b) -> float:
        """Probability that player_a beats player_b, using ratings known now."""
        return expected_score(self.ratings[player_a], self.ratings[player_b])

    def update(self, winner, loser) -> float:
        """Record a result and return the winner's pre-match win probability.

        The winner gains k * (1 - expected), the loser loses the same amount:
        an upset moves the ratings a lot, an expected result barely moves them.
        """
        p_winner = self.win_probability(winner, loser)
        delta = self.k * (1.0 - p_winner)
        self.ratings[winner] += delta
        self.ratings[loser] -= delta
        return p_winner


def run_elo(matches: pd.DataFrame, k: float = DEFAULT_K) -> tuple[pd.DataFrame, EloRatings]:
    """Replay matches in order (they must already be sorted by time).

    Returns a copy of the matches with three new columns, all computed BEFORE
    the match result is applied, so there is no leak from the future:
    winner_elo, loser_elo and p_winner (the model's probability for the winner).
    """
    elo = EloRatings(k=k)
    winner_elo, loser_elo, p_winner = [], [], []
    for winner, loser in zip(matches["winner_id"], matches["loser_id"]):
        winner_elo.append(elo.ratings[winner])
        loser_elo.append(elo.ratings[loser])
        p_winner.append(elo.update(winner, loser))
    result = matches.copy()
    result["winner_elo"] = winner_elo
    result["loser_elo"] = loser_elo
    result["p_winner"] = p_winner
    return result, elo


def evaluate(p_winner: pd.Series) -> dict:
    """Score predictions given the probability assigned to the real winner.

    log_loss: mean of -log(p), lower is better (0.693 = always guessing 50%).
    accuracy: share of matches where the winner had the higher rating (p > 0.5).
    Ties (p == 0.5, e.g. two new players) count as half a hit.
    """
    p = p_winner.clip(1e-15, 1 - 1e-15)
    log_loss = float(-p.map(math.log).mean())
    accuracy = float(((p_winner > 0.5) + 0.5 * (p_winner == 0.5)).mean())
    return {"log_loss": log_loss, "accuracy": accuracy, "matches": int(len(p))}


# Matches with this surface have no surface information to learn from.
UNKNOWN_SURFACE = "Unknown"


class SurfaceElo:
    """One overall rating per player, plus one rating per player and per surface.

    A prediction blends the two:
        rating = (1 - surface_weight) * overall + surface_weight * surface
    surface_weight=0 is classic Elo, surface_weight=1 ignores other surfaces.
    """

    def __init__(self, k: float = DEFAULT_K, surface_weight: float = 0.5):
        if not 0.0 <= surface_weight <= 1.0:
            raise ValueError("surface_weight must be between 0 and 1")
        self.surface_weight = surface_weight
        self.overall = EloRatings(k=k)
        self.surfaces = defaultdict(lambda: EloRatings(k=k))

    def rating(self, player, surface: str) -> float:
        """Blended rating of a player on a surface."""
        overall = self.overall.ratings[player]
        if surface == UNKNOWN_SURFACE:
            return overall
        on_surface = self.surfaces[surface].ratings[player]
        return (1 - self.surface_weight) * overall + self.surface_weight * on_surface

    def win_probability(self, player_a, player_b, surface: str) -> float:
        """Probability that player_a beats player_b on this surface."""
        return expected_score(self.rating(player_a, surface), self.rating(player_b, surface))

    def update(self, winner, loser, surface: str) -> float:
        """Record a result and return the winner's pre-match win probability.

        The overall and the surface ratings are each updated from their own
        expectation, as two independent Elo systems.
        """
        p_winner = self.win_probability(winner, loser, surface)
        self.overall.update(winner, loser)
        if surface != UNKNOWN_SURFACE:
            self.surfaces[surface].update(winner, loser)
        return p_winner


def run_surface_elo(
    matches: pd.DataFrame, k: float = DEFAULT_K, surface_weight: float = 0.5
) -> tuple[pd.DataFrame, SurfaceElo]:
    """Same as run_elo, but predictions also use the surface of each match.

    Returns a copy of the matches with a p_winner column computed before
    each result is applied.
    """
    elo = SurfaceElo(k=k, surface_weight=surface_weight)
    columns = zip(matches["winner_id"], matches["loser_id"], matches["surface"])
    result = matches.copy()
    result["p_winner"] = [elo.update(w, l, surface) for w, l, surface in columns]
    return result, elo
