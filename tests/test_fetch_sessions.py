import pandas as pd

from apex.ingest import fetch_sessions


def test_scheduled_sessions_uses_only_event_sessions():
    event = {
        "Session1": "Practice 1",
        "Session2": "Practice 2",
        "Session3": "Sprint Shootout",
        "Session4": "Sprint",
        "Session5": "Race",
    }

    assert fetch_sessions._scheduled_sessions(event) == [
        ("FP1", "Practice 1"),
        ("FP2", "Practice 2"),
        ("SQ", "Sprint Shootout"),
        ("S", "Sprint"),
        ("R", "Race"),
    ]


def test_fetch_one_saves_laps_results_and_weather(monkeypatch, tmp_path):
    class FakeSession:
        results = pd.DataFrame({"result": [1]})
        laps = pd.DataFrame({"lap": [1]})
        weather_data = pd.DataFrame({"weather": [1]})

    monkeypatch.setattr(fetch_sessions.config, "RAW", tmp_path)
    monkeypatch.setattr(fetch_sessions.tif1, "get_session", lambda *args: FakeSession())

    fetch_sessions.fetch_one(2023, 1, "Bahrain Grand Prix", "Race", "R")

    out = tmp_path / "2023" / "01" / "R"
    assert (out / "laps.parquet").exists()
    assert (out / "results.parquet").exists()
    assert (out / "weather.parquet").exists()


def test_fetch_one_still_saves_laps_when_optional_tables_are_missing(monkeypatch, tmp_path):
    class FakeSession:
        laps = pd.DataFrame({"lap": [1]})  # no results, no weather_data

    monkeypatch.setattr(fetch_sessions.config, "RAW", tmp_path)
    monkeypatch.setattr(fetch_sessions.tif1, "get_session", lambda *args: FakeSession())

    fetch_sessions.fetch_one(2023, 1, "Bahrain Grand Prix", "Practice 1", "FP1")

    out = tmp_path / "2023" / "01" / "FP1"
    assert (out / "laps.parquet").exists()
    assert not (out / "results.parquet").exists()