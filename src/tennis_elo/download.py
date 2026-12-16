"""Download yearly ATP match files.

The data was collected by Jeff Sackmann (CC BY-NC-SA 4.0). His original
repository is no longer online, so we read it from a public archive.
The URL points to one fixed commit: everyone gets exactly the same files.
"""

import urllib.request
from pathlib import Path

ARCHIVE_COMMIT = "83733587353df8a41f2fd4f516147d5aa83f5a8d"
BASE_URL = (
    "https://raw.githubusercontent.com/Aneeshers/tennis-sackmann-archive/"
    f"{ARCHIVE_COMMIT}/atp"
)

FIRST_YEAR = 2000
LAST_YEAR = 2025  # last complete season in the archive


def match_filename(year: int) -> str:
    return f"atp_matches_{year}.csv"


def fetch(url: str) -> bytes:
    with urllib.request.urlopen(url, timeout=60) as response:
        return response.read()


def download_matches(
    data_dir: Path,
    first_year: int = FIRST_YEAR,
    last_year: int = LAST_YEAR,
    fetcher=fetch,
) -> list[Path]:
    """Download one CSV per season into data_dir and return their paths.

    Files already on disk are not downloaded again. `fetcher` can be replaced
    in tests so that they never touch the network.
    """
    data_dir.mkdir(parents=True, exist_ok=True)
    paths = []
    for year in range(first_year, last_year + 1):
        path = data_dir / match_filename(year)
        if not path.exists():
            content = fetcher(f"{BASE_URL}/{match_filename(year)}")
            # Write to a temporary file first: an interrupted run must not
            # leave a half-written CSV that would be skipped next time.
            partial = path.with_suffix(".part")
            partial.write_bytes(content)
            partial.replace(path)
        paths.append(path)
    return paths
