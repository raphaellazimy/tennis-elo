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

## Surface Elo and tuning

```bash
python scripts/tune_elo.py   # grid search on 2002-2018, test on 2019-2025
```

Each player also gets one rating per surface. A prediction blends the two:
`(1 - w) * overall + w * surface`, where `w` is the surface weight.

`K` and `w` are chosen on 2002-2018 by log-loss, then judged on 2019-2025, which played
no part in the choice. Each model uses its own best `K`:

| Test 2019-2025 (18,713 matches) | K | w | Log-loss | Accuracy |
|---|---|---|---|---|
| Classic Elo | 24 | 0 | 0.628 | 63.7% |
| Surface Elo | 40 | 0.5 | 0.625 | 64.3% |

Log-loss by surface:

| Surface | Classic | Surface Elo |
|---|---|---|
| Hard | 0.622 | 0.621 |
| Clay | 0.646 | 0.637 |
| Grass | 0.612 | 0.609 |

The gain is small overall and comes mostly from clay. Both models do worse on 2019-2025
than on the tuning years (about 0.598 for surface Elo), so recent matches look harder to
predict; this project has not investigated why.
