"""Tune K and the surface weight on 2002-2018, then evaluate on 2019-2025."""

from pathlib import Path

import pandas as pd

from tennis_elo.elo import evaluate, run_surface_elo
from tennis_elo.tuning import grid_search, in_period

ROOT = Path(__file__).resolve().parent.parent

# 2000-2001 only warm up the ratings.
TUNE_START, TUNE_END, TEST_END = "2002-01-01", "2019-01-01", "2026-01-01"
KS = [16, 24, 32, 40, 48]
WEIGHTS = [0.0, 0.25, 0.5, 0.75, 1.0]

matches = pd.read_csv(ROOT / "data" / "processed" / "matches.csv", parse_dates=["tourney_date"])
table = grid_search(matches, KS, WEIGHTS, TUNE_START, TUNE_END)
print("Best settings on 2002-2018:")
print(table.head(5).to_string(index=False))

# Each model gets its best K, chosen on the tuning years only.
chosen = {
    "classic": table[table["surface_weight"] == 0.0].iloc[0],
    "surface": table.iloc[0],
}
print("\nTest on 2019-2025 (never used to choose anything):")
for name, row in chosen.items():
    result, _ = run_surface_elo(matches, k=row["k"], surface_weight=row["surface_weight"])
    test = result[in_period(result, TUNE_END, TEST_END)]
    print(f"{name}: K={row['k']:g}, surface_weight={row['surface_weight']:g}", evaluate(test["p_winner"]))
    for surface in ("Hard", "Clay", "Grass"):
        print(f"    {surface}", evaluate(test.loc[test["surface"] == surface, "p_winner"]))
