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

## Baseline: logistic regression

```bash
python scripts/compare_models.py   # fit on 2002-2018, compare the three models on 2019-2025
```

The baseline ignores match history and only reads three differences between the players,
all known before the match: official ranking (log scale), ranking points (log scale) and
age. It has no intercept, so swapping the two players gives exactly `1 - p`.

| Test 2019-2025 (18,713 matches) | Log-loss | Accuracy | Calibration error |
|---|---|---|---|
| Logistic regression | 0.628 | 64.1% | 2.2% |
| Classic Elo | 0.628 | 63.7% | 3.1% |
| Surface Elo | 0.625 | 64.3% | 3.1% |

The calibration error is the average gap between the favourite's predicted probability and
how often the favourite really won, over five confidence bins. All three models are
overconfident on this period: favourites win a bit less often than predicted.

The baseline is about as good as classic Elo: the official ranking already summarises a
lot of recent results. Surface Elo is ahead, but only slightly (0.003 in log-loss), and no
significance test has been run on that gap.

## Analysis notebook

[notebooks/analysis.ipynb](notebooks/analysis.ipynb) shows the ratings of six top players over
time, calibration curves, log-loss by season and by surface, and the biggest upsets.

```bash
pip install -e ".[notebook]"
jupyter notebook notebooks/analysis.ipynb
```

One finding: surface Elo's log-loss rises from 2016 on, before the test period starts, so the
weaker test score is not only an effect of tuning on past seasons. The cause is not known yet.

## Dashboard

```bash
streamlit run app/streamlit_app.py
```

Three tabs, once the data is downloaded and cleaned:

- **Rankings**: best active players, overall or on one surface.
- **Match predictor**: pick two players and a surface to get the surface Elo win
  probability and their head-to-head record.
- **Rating history**: classic Elo of the chosen players over time.

The logic lives in [dashboard.py](src/tennis_elo/dashboard.py) and is tested without Streamlit;
[the app](app/streamlit_app.py) only displays it.
