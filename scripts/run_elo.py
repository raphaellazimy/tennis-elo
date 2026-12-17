"""Run classic Elo over the cleaned matches and print how good it is."""

from pathlib import Path

import pandas as pd

from tennis_elo.elo import run_elo, evaluate

ROOT = Path(__file__).resolve().parent.parent

matches = pd.read_csv(ROOT / "data" / "processed" / "matches.csv", parse_dates=["tourney_date"])
for k in (16, 32, 64):
    result, elo = run_elo(matches, k=k)
    # Skip the first 2 years: ratings are still close to the 1500 starting point.
    warmed_up = result[result["tourney_date"] >= "2002-01-01"]
    print(f"K={k}", evaluate(warmed_up["p_winner"]))

result, elo = run_elo(matches)
top = sorted(elo.ratings.items(), key=lambda item: -item[1])[:5]
names = dict(zip(matches["winner_id"], matches["winner_name"]))
print("Top 5 final ratings (K=32):")
for player_id, rating in top:
    print(f"  {names.get(player_id, player_id)}: {rating:.0f}")
