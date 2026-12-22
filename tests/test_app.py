"""Smoke test: the dashboard runs from start to end on a tiny data file."""

from pathlib import Path

from streamlit.testing.v1 import AppTest

from test_dashboard import MATCHES

APP = Path(__file__).resolve().parent.parent / "app" / "streamlit_app.py"


def test_app_runs(tmp_path, monkeypatch):
    path = tmp_path / "matches.csv"
    MATCHES.to_csv(path, index=False)
    monkeypatch.setenv("TENNIS_ELO_MATCHES", str(path))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert len(app.metric) == 2  # one win probability per player


def test_app_explains_missing_data(tmp_path, monkeypatch):
    monkeypatch.setenv("TENNIS_ELO_MATCHES", str(tmp_path / "missing.csv"))
    app = AppTest.from_file(str(APP), default_timeout=60).run()
    assert not app.exception
    assert "download_data" in app.error[0].value
