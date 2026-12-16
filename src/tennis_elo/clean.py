"""Turn the raw season files into one clean, chronologically ordered table."""

from pathlib import Path

import pandas as pd

# The data only gives the date on which a tournament started, not the date of
# each match. Inside a tournament we therefore order matches by round.
ROUND_ORDER = {
    "ER": 0,  # early rounds
    "RR": 1,  # round robin
    "R128": 2,
    "R64": 3,
    "R32": 4,
    "R16": 5,
    "QF": 6,
    "SF": 7,
    "BR": 8,  # bronze medal match
    "F": 9,
}

COLUMNS = [
    "tourney_id",
    "tourney_name",
    "tourney_date",
    "tourney_level",
    "surface",
    "round",
    "best_of",
    "match_num",
    "winner_id",
    "winner_name",
    "winner_rank",
    "winner_rank_points",
    "winner_age",
    "loser_id",
    "loser_name",
    "loser_rank",
    "loser_rank_points",
    "loser_age",
    "score",
]

# Scores meaning that the match was never played to a result.
NOT_PLAYED = r"W/O|Walkover|abandoned|unfinished|ABD"
# Scores meaning that the match started but a player retired or was defaulted.
ENDED_EARLY = r"RET|DEF|Def\.|Default"


def load_raw(raw_dir: Path) -> pd.DataFrame:
    """Read and concatenate every season file found in raw_dir."""
    paths = sorted(raw_dir.glob("atp_matches_*.csv"))
    if not paths:
        raise FileNotFoundError(f"no match files in {raw_dir}")
    return pd.concat((pd.read_csv(path) for path in paths), ignore_index=True)


def clean_matches(raw: pd.DataFrame) -> pd.DataFrame:
    """Keep played matches and sort them from oldest to newest.

    Adds a boolean `ended_early` column (retirement or default): these matches
    have a real winner, so they are kept, but later steps may treat them apart.
    """
    unknown_rounds = set(raw["round"]) - set(ROUND_ORDER)
    if unknown_rounds:
        raise ValueError(f"unknown rounds: {sorted(map(str, unknown_rounds))}")

    matches = raw[COLUMNS].dropna(subset=["winner_id", "loser_id", "tourney_date"])
    score = matches["score"].fillna("")
    matches = matches[~score.str.contains(NOT_PLAYED, case=False)].copy()

    matches["ended_early"] = matches["score"].fillna("").str.contains(ENDED_EARLY)
    matches["surface"] = matches["surface"].fillna("Unknown")
    matches["tourney_date"] = pd.to_datetime(
        matches["tourney_date"].astype(int).astype(str), format="%Y%m%d"
    )
    matches["round_order"] = matches["round"].map(ROUND_ORDER)
    matches = matches.sort_values(
        ["tourney_date", "tourney_id", "round_order", "match_num"]
    )
    return matches.drop(columns="round_order").reset_index(drop=True)
