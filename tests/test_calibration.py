import pandas as pd
import pytest

from tennis_elo.calibration import calibration_table, expected_calibration_error


def test_table_looks_at_the_favourite_of_each_match():
    # Three times a 75% favourite won, once that favourite lost (winner had 25%).
    table = calibration_table(pd.Series([0.75, 0.75, 0.75, 0.25]))
    assert len(table) == 1
    assert table["matches"].iloc[0] == 4
    assert table["predicted"].iloc[0] == pytest.approx(0.75)
    assert table["observed"].iloc[0] == pytest.approx(0.75)


def test_even_match_counts_as_half_a_win():
    table = calibration_table(pd.Series([0.5, 0.5]))
    assert table["observed"].iloc[0] == 0.5
    assert expected_calibration_error(pd.Series([0.5, 0.5])) == 0.0


def test_overconfident_model_has_a_large_error():
    # Says 95% but the favourite wins only half of the time.
    p_winner = pd.Series([0.95, 0.05])
    assert expected_calibration_error(p_winner) == pytest.approx(0.45)


def test_error_is_weighted_by_bin_size():
    # Bin 0.9-1.0: two matches, gap 0.05. Bin 0.5-0.6: two matches, gap 0.05.
    p_winner = pd.Series([0.95, 0.95, 0.55, 0.45])
    assert expected_calibration_error(p_winner) == pytest.approx(0.05)
