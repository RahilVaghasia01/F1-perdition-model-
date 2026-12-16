import pandas as pd
import pytest
from fastapi.testclient import TestClient

from apex.serve import api


def _predictions():
    return pd.DataFrame(
        {
            "season": [2024, 2024, 2024],
            "round": [1, 1, 2],
            "event": ["Bahrain GP", "Bahrain GP", "Saudi GP"],
            "driver": ["VER", "NOR", "VER"],
            "driver_id": ["max_verstappen", "norris", "max_verstappen"],
            "team_id": ["red_bull", "mclaren", "red_bull"],
            "grid_clean": [1.0, 2.0, 1.0],
            "predicted_position": [2, 1, 1],
            "p_podium": [0.6, 0.7, 0.8],
            "p_dnf": [0.05, 0.04, 0.05],
            "finish": [1.0, None, None],
        }
    )


@pytest.fixture()
def client(tmp_path, monkeypatch):
    _predictions().to_parquet(tmp_path / "predictions.parquet")
    monkeypatch.setattr(api.config, "SERVED", tmp_path)
    api._predictions.cache_clear()
    yield TestClient(api.app)
    api._predictions.cache_clear()


def test_health(client):
    assert client.get("/health").json() == {"status": "ok"}


def test_races_lists_each_race_once(client):
    races = client.get("/races", params={"season": 2024}).json()

    assert [r["round"] for r in races] == [1, 2]


def test_prediction_is_sorted_by_predicted_position_with_nulls_for_unknowns(client):
    body = client.get("/predictions/2024/1").json()

    assert body["event"] == "Bahrain GP"
    assert [d["driver"] for d in body["drivers"]] == ["NOR", "VER"]
    assert body["drivers"][0]["finish"] is None


def test_unknown_race_is_a_404(client):
    assert client.get("/predictions/1999/1").status_code == 404


def test_missing_predictions_file_is_a_503(tmp_path, monkeypatch):
    monkeypatch.setattr(api.config, "SERVED", tmp_path)
    api._predictions.cache_clear()

    assert TestClient(api.app).get("/races").status_code == 503