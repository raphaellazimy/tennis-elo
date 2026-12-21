"""Compare the logistic regression baseline with both Elo models on 2019-2025."""

from pathlib import Path

import pandas as pd

from tennis_elo.baseline import FEATURES, fit_baseline, predict_winner
from tennis_elo.calibration import calibration_table, expected_calibration_error
from tennis_elo.elo import evaluate, run_surface_elo
from tennis_elo.tuning import in_period

ROOT = Path(__file__).resolve().parent.parent

# Same split as tune_elo.py: fit or tune on the past, test on later seasons.
TRAIN_START, TEST_START, TEST_END = "2002-01-01", "2019-01-01", "2026-01-01"
# (K, surface_weight) chosen by tune_elo.py on 2002-2018.
ELO_SETTINGS = {"Classic Elo": (24, 0.0), "Surface Elo": (40, 0.5)}

matches = pd.read_csv(ROOT / "data" / "processed" / "matches.csv", parse_dates=["tourney_date"])
test_rows = in_period(matches, TEST_START, TEST_END)

model = fit_baseline(matches[in_period(matches, TRAIN_START, TEST_START)])
predictions = {"Logistic regression": predict_winner(model, matches[test_rows])}
for name, (k, weight) in ELO_SETTINGS.items():
    result, _ = run_surface_elo(matches, k=k, surface_weight=weight)
    predictions[name] = result.loc[test_rows, "p_winner"]

print("Logistic regression weights:", dict(zip(FEATURES, model.coef_[0].round(3).tolist())))
print("\nTest on 2019-2025:")
for name, p_winner in predictions.items():
    scores = evaluate(p_winner)
    print(
        f"{name:20s} log-loss {scores['log_loss']:.3f}  accuracy {scores['accuracy']:.1%}  "
        f"calibration error {expected_calibration_error(p_winner):.1%}  ({scores['matches']} matches)"
    )

for name, p_winner in predictions.items():
    print(f"\nCalibration of {name}:")
    print(calibration_table(p_winner).to_string(index=False, float_format="{:.3f}".format))
