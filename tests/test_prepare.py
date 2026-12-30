import pandas as pd

from tennis_elo.clean import COLUMNS
from tennis_elo.prepare import prepare_matches


def fake_season(url: str) -> bytes:
    """One final per season, built from the year found in the file name."""
    year = url.rsplit("_", 1)[1].removesuffix(".csv")
    row = dict.fromkeys(COLUMNS, 1)
    row.update(
        tourney_id=f"{year}-1", tourney_date=f"{year}0101", round="F",
        surface="Clay", loser_id=2, score="6-4 6-4",
    )
    return pd.DataFrame([row]).to_csv(index=False).encode()


def test_prepare_matches_writes_one_clean_file(tmp_path):
    matches, path = prepare_matches(tmp_path, fetcher=fake_season)

    assert path == tmp_path / "processed" / "matches.csv"
    assert len(matches) == 26  # one match for each season, 2000-2025
    assert len(pd.read_csv(path)) == 26
    assert not list(path.parent.glob("*.part"))
