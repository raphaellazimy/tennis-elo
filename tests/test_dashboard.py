import pandas as pd

from tennis_elo.dashboard import build_ratings, head_to_head, leaderboard


def make_matches(rows):
    """Build matches from (date, surface, winner_id, loser_id) tuples."""
    return pd.DataFrame(
        [
            {
                "tourney_date": pd.Timestamp(date),
                "surface": surface,
                "winner_id": winner,
                "winner_name": f"Player {winner}",
                "loser_id": loser,
                "loser_name": f"Player {loser}",
            }
            for date, surface, winner, loser in rows
        ]
    )


MATCHES = make_matches(
    [
        ("2020-01-06", "Hard", 3, 4),  # player 3 and 4 then stop playing
        ("2024-01-08", "Hard", 1, 2),
        ("2024-05-06", "Clay", 2, 1),
        ("2024-07-01", "Grass", 1, 2),
    ]
)


def test_build_ratings_counts_matches_and_last_date():
    _, players = build_ratings(MATCHES)
    assert players.loc[1, "matches"] == 3
    assert players.loc[1, "name"] == "Player 1"
    assert players.loc[4, "last_date"] == pd.Timestamp("2020-01-06")


def test_leaderboard_hides_inactive_players():
    model, players = build_ratings(MATCHES)
    table = leaderboard(model, players, min_matches=1)
    assert list(table["name"]) == ["Player 1", "Player 2"]
    assert list(table.index) == [1, 2]


def test_leaderboard_depends_on_surface():
    model, players = build_ratings(MATCHES)
    assert leaderboard(model, players, "Clay", min_matches=1).iloc[0]["name"] == "Player 2"
    assert leaderboard(model, players, "Grass", min_matches=1).iloc[0]["name"] == "Player 1"


def test_leaderboard_requires_enough_matches():
    model, players = build_ratings(MATCHES)
    assert leaderboard(model, players, min_matches=10).empty


def test_head_to_head():
    assert head_to_head(MATCHES, 1, 2) == (2, 1)
    assert head_to_head(MATCHES, 2, 1) == (1, 2)
    assert head_to_head(MATCHES, 1, 3) == (0, 0)
