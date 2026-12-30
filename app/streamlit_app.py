"""Streamlit dashboard: rankings, match predictor and rating history.

Run with: streamlit run app/streamlit_app.py
"""

import os
from pathlib import Path

import pandas as pd
import streamlit as st

from tennis_elo.analysis import ELO_SETTINGS, rating_history
from tennis_elo.dashboard import build_ratings, head_to_head, leaderboard
from tennis_elo.prepare import prepare_matches

DATA_DIR = Path(__file__).resolve().parent.parent / "data"
DEFAULT_PATH = DATA_DIR / "processed" / "matches.csv"
# The environment variable lets the tests use a tiny file instead.
MATCHES_PATH = Path(os.environ.get("TENNIS_ELO_MATCHES", DEFAULT_PATH))
SURFACES = ["Hard", "Clay", "Grass"]


# Streamlit reruns this whole script at every click: the cache avoids reading
# the file and replaying every match each time.
@st.cache_data
def load_matches(path: Path) -> pd.DataFrame:
    return pd.read_csv(path, parse_dates=["tourney_date"])


@st.cache_resource
def load_ratings(path: Path):
    return build_ratings(load_matches(path))


@st.cache_data
def load_history(path: Path, names: tuple[str, ...]) -> pd.DataFrame:
    k, _ = ELO_SETTINGS["Classic Elo"]
    history = rating_history(load_matches(path), list(names), k=k)
    # Several matches share the tournament start date: keep the rating after the last one.
    return history.drop_duplicates(["player", "date"], keep="last")


st.set_page_config(page_title="Tennis Elo", page_icon="🎾")
st.title("Tennis Elo ratings")

# A freshly deployed app has no data (it is not in the repository): fetch it once.
if not MATCHES_PATH.exists() and MATCHES_PATH == DEFAULT_PATH:
    with st.spinner("First start: downloading the match data..."):
        try:
            prepare_matches(DATA_DIR)
        except OSError as error:  # network or disk problem
            st.error(f"Could not prepare the data: {error}")
            st.stop()

if not MATCHES_PATH.exists():
    st.error("No data yet. Run `python scripts/download_data.py` then `python scripts/clean_data.py`.")
    st.stop()

matches = load_matches(MATCHES_PATH)
model, players = load_ratings(MATCHES_PATH)
st.caption(
    f"{len(matches):,} ATP matches, last tournament starting "
    f"{matches['tourney_date'].max():%d %B %Y}. Data by Jeff Sackmann (CC BY-NC-SA 4.0)."
)

# Most experienced players first, so that the default choices are well-known names.
player_ids = players.sort_values("matches", ascending=False).index.tolist()


def player_name(player_id) -> str:
    return players.loc[player_id, "name"]


rankings_tab, predictor_tab, history_tab = st.tabs(["Rankings", "Match predictor", "Rating history"])

with rankings_tab:
    choice = st.selectbox("Surface", ["Overall", *SURFACES])
    table = leaderboard(model, players, None if choice == "Overall" else choice)
    st.dataframe(table.style.format({"rating": "{:.0f}"}), width="stretch")
    st.caption("Players seen in the last 365 days of the data, with at least 20 matches.")

with predictor_tab:
    left, right = st.columns(2)
    player_a = left.selectbox("Player A", player_ids, index=0, format_func=player_name)
    player_b = right.selectbox(
        "Player B", player_ids, index=min(1, len(player_ids) - 1), format_func=player_name
    )
    surface = st.radio("Match surface", SURFACES, horizontal=True)
    if player_a == player_b:
        st.warning("Choose two different players.")
    else:
        p_a = model.win_probability(player_a, player_b, surface)
        left.metric("Win probability", f"{p_a:.0%}")
        right.metric("Win probability", f"{1 - p_a:.0%}")
        wins_a, wins_b = head_to_head(matches, player_a, player_b)
        st.write(f"Head to head in the data: **{wins_a} - {wins_b}**")
        st.caption(
            "Uses each player's latest rating, even if retired. "
            "The model tends to be a little overconfident."
        )

with history_tab:
    chosen = st.multiselect("Players", player_ids, default=player_ids[:3], format_func=player_name)
    if chosen:
        history = load_history(MATCHES_PATH, tuple(player_name(p) for p in chosen))
        st.line_chart(history, x="date", y="rating", color="player")
    st.caption("Classic Elo after each match. A straight segment means a break from the tour.")
