"""Download the season files and build the clean matches table in one step."""

from pathlib import Path

import pandas as pd

from tennis_elo.clean import clean_matches, load_raw
from tennis_elo.download import download_matches, fetch
from tennis_elo.files import atomic_write


def prepare_matches(data_dir: Path, fetcher=fetch) -> tuple[pd.DataFrame, Path]:
    """Build data_dir/processed/matches.csv, downloading what is missing.

    Returns the clean matches and the path of the file written. `fetcher` can
    be replaced in tests so that they never touch the network.
    """
    raw_dir = data_dir / "raw"
    download_matches(raw_dir, fetcher=fetcher)
    matches = clean_matches(load_raw(raw_dir))

    output = data_dir / "processed" / "matches.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    # Same reason as for the downloads: never leave a half-written file.
    atomic_write(output, matches.to_csv(index=False).encode("utf-8"))
    return matches, output
