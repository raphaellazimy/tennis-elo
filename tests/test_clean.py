import pandas as pd
import pytest

from tennis_elo.clean import COLUMNS, clean_matches, load_raw


def make_match(**values):
    """One raw row with sensible defaults; tests override what they need."""
    row = dict.fromkeys(COLUMNS)
    row.update(
        tourney_id="2024-001",
        tourney_date=20240101,
        surface="Hard",
        round="R32",
        match_num=1,
        winner_id=1,
        loser_id=2,
        score="6-4 6-4",
    )
    row.update(values)
    return row


def test_walkovers_and_abandoned_matches_are_removed():
    raw = pd.DataFrame(
        [
            make_match(score="W/O", winner_id=10),
            make_match(score="Walkover", winner_id=11),
            make_match(score="Played and abandoned", winner_id=12),
            make_match(winner_id=13),
        ]
    )

    assert clean_matches(raw)["winner_id"].tolist() == [13]


def test_retirements_are_kept_and_flagged():
    raw = pd.DataFrame(
        [
            make_match(score="6-4 2-0 RET", match_num=1),
            make_match(score="6-4 DEF", match_num=2),
            make_match(score="7-6(3) 6-4", match_num=3),
        ]
    )

    assert clean_matches(raw)["ended_early"].tolist() == [True, True, False]


def test_matches_are_ordered_by_date_then_round():
    raw = pd.DataFrame(
        [
            make_match(round="F", match_num=1, winner_id=3),
            make_match(tourney_date=20231225, tourney_id="2023-999", winner_id=1),
            make_match(round="R32", match_num=2, winner_id=2),
        ]
    )

    matches = clean_matches(raw)

    assert matches["winner_id"].tolist() == [1, 2, 3]
    assert matches["tourney_date"].iloc[0] == pd.Timestamp("2023-12-25")


def test_missing_surface_becomes_unknown():
    raw = pd.DataFrame([make_match(surface=None)])

    assert clean_matches(raw)["surface"].tolist() == ["Unknown"]


def test_unknown_round_is_an_error():
    raw = pd.DataFrame([make_match(round="R256")])

    with pytest.raises(ValueError, match="R256"):
        clean_matches(raw)


def test_load_raw_concatenates_season_files(tmp_path):
    for year in (2001, 2000):
        pd.DataFrame([{"year": year}]).to_csv(
            tmp_path / f"atp_matches_{year}.csv", index=False
        )

    assert load_raw(tmp_path)["year"].tolist() == [2000, 2001]


def test_load_raw_without_files_is_an_error(tmp_path):
    with pytest.raises(FileNotFoundError):
        load_raw(tmp_path)
