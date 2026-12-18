import pandas as pd
import pytest

from tennis_elo.tuning import grid_search, in_period


def make_matches(rows):
    """rows: (date, winner_id, loser_id), all played on clay."""
    frame = pd.DataFrame(rows, columns=["tourney_date", "winner_id", "loser_id"])
    frame["tourney_date"] = pd.to_datetime(frame["tourney_date"])
    frame["surface"] = "Clay"
    return frame


MATCHES = make_matches(
    [("2000-01-01", 1, 2), ("2001-01-01", 1, 2), ("2002-01-01", 1, 2), ("2003-01-01", 2, 1)]
)


def test_in_period_includes_start_and_excludes_end():
    assert in_period(MATCHES, "2001-01-01", "2003-01-01").tolist() == [False, True, True, False]


def test_grid_search_scores_every_pair_best_first():
    table = grid_search(MATCHES, [16, 32], [0.0, 0.5], "2001-01-01", "2003-01-01")
    assert len(table) == 4
    assert table["log_loss"].is_monotonic_increasing
    assert (table["matches"] == 2).all()
    # Player 1 keeps winning in the window, so reacting faster is better.
    assert table["k"].iloc[0] == 32


def test_grid_search_ignores_matches_after_the_window():
    later_changed = MATCHES.copy()
    later_changed.loc[3, ["winner_id", "loser_id"]] = [1, 2]
    args = ([16, 32], [0.5], "2001-01-01", "2003-01-01")
    pd.testing.assert_frame_equal(grid_search(MATCHES, *args), grid_search(later_changed, *args))


def test_grid_search_rejects_an_empty_window():
    with pytest.raises(ValueError):
        grid_search(MATCHES, [32], [0.5], "2010-01-01", "2011-01-01")
