"""Compare the logistic regression baseline with both Elo models on 2019-2025."""

from pathlib import Path

import pandas as pd

from tennis_elo.analysis import TEST_START, TRAIN_START, model_predictions
from tennis_elo.baseline import FEATURES, fit_baseline
from tennis_elo.calibration import calibration_table, expected_calibration_error
from tennis_elo.elo import evaluate
from tennis_elo.tuning import in_period

ROOT = Path(__file__).resolve().parent.parent

matches = pd.read_csv(ROOT / "data" / "processed" / "matches.csv", parse_dates=["tourney_date"])
predictions = model_predictions(matches)
model = fit_baseline(matches[in_period(matches, TRAIN_START, TEST_START)])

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
