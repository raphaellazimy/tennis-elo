"""Build data/processed/matches.csv from the raw season files."""

from pathlib import Path

from tennis_elo.clean import clean_matches, load_raw

DATA_DIR = Path(__file__).resolve().parent.parent / "data"

if __name__ == "__main__":
    raw = load_raw(DATA_DIR / "raw")
    matches = clean_matches(raw)
    output = DATA_DIR / "processed" / "matches.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    matches.to_csv(output, index=False)
    print(f"{len(raw)} raw rows -> {len(matches)} matches written to {output}")
