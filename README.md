# tennis-elo

Elo ratings for professional men's tennis, built on ATP match data.

**Status:** work in progress.

## Setup

```bash
python -m venv .venv
.venv/Scripts/activate      # Windows (use `source .venv/bin/activate` elsewhere)
pip install -e ".[dev]"
pytest
```

## Data

```bash
python scripts/download_data.py   # 2000-2025 seasons into data/raw/
python scripts/clean_data.py      # builds data/processed/matches.csv
```

The match data was collected by **Jeff Sackmann** and is licensed
[CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/) (non-commercial use).
His original repository is no longer online, so the script reads a fixed commit of
[this public archive](https://github.com/Aneeshers/tennis-sackmann-archive).
The data is not part of this repository, and the MIT license covers the code only.

### Cleaning choices

- Walkovers and abandoned matches are removed: no result was played out.
- Retirements and defaults are kept and flagged in `ended_early`.
- Matches are sorted by tournament start date, then by round, so that a rating
  computed before a match never uses results from later rounds.
- A missing surface is recorded as `Unknown`.

## Classic Elo

```bash
python scripts/run_elo.py   # replays 2000-2025 and prints log-loss / accuracy for K=16, 32, 64
```

Every player starts at 1500. Before each match the model predicts the winner's
probability `1 / (1 + 10^((r_loser - r_winner) / 400))`, then moves both ratings by
`K * (1 - p)`. Predictions are computed before the result is applied, so nothing leaks
from the future. First results (matches from 2002, K=32): log-loss 0.611, accuracy 66.1%
(a coin flip gives 0.693 and 50%). Ratings of retired players stay frozen at their last value.
