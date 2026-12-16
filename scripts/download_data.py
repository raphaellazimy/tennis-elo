"""Download the raw ATP match files into data/raw/."""

from pathlib import Path

from tennis_elo.download import download_matches

RAW_DIR = Path(__file__).resolve().parent.parent / "data" / "raw"

if __name__ == "__main__":
    paths = download_matches(RAW_DIR)
    print(f"{len(paths)} season files in {RAW_DIR}")
