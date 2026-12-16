import numpy as np
import pandas as pd

from apex.features.build import FEATURES
from apex.serve import predictions


def _features():
    rows = []
    for season in (2018, 2019, 2020):
        for round_number in (1, 2):
            for position, driver in enumerate(["a", "b", "c", "d", "e"], start=1):
                row = {
                    "season": season, "round": round_number, "driver": driver,
                    "driver_id": driver, "team_id": "t", "finish": float(position),
                    "classified": position != 5,
                }
                row.update({name: float(position) for name in FEATURES})
                rows.append(row)
    return pd.DataFrame(rows)


def test_predictions_are_out_of_sample_and_ranked_within_each_race(monkeypatch):
    features = _features()
    events = pd.DataFrame(
        {
            "season": [2018, 2018, 2019, 2019, 2020, 2020],
            "round": [1, 2, 1, 2, 1, 2],
            "event": ["A GP", "B GP", "A GP", "B GP", "A GP", "B GP"],
        }
    )
    trained_on = []

    class Reg:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            trained_on.append(set(features.loc[X.index, "season"]))
            return self

        def predict(self, X):
            return np.zeros(len(X))

    class Clf:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            return self

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr(predictions.lgb, "LGBMRegressor", Reg)
    monkeypatch.setattr(predictions.lgb, "LGBMClassifier", Clf)

    table = predictions.build_predictions(features, events, first_test_season=2019)

    assert trained_on == [{2018}, {2018, 2019}]
    assert set(table["season"]) == {2019, 2020}
    for _, race in table.groupby(["season", "round"]):
        assert sorted(race["predicted_position"]) == [1, 2, 3, 4, 5]
    assert (table["p_podium"] == 0.5).all()
    assert set(table["event"]) == {"A GP", "B GP"}