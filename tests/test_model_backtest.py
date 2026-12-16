import numpy as np
import pandas as pd

from apex.evaluate import model_backtest
from apex.features.build import FEATURES


def _features():
    rows = []
    for season in (2018, 2019, 2020):
        for round_number in (1, 2):
            for position, driver in enumerate(["a", "b", "c"], start=1):
                row = {
                    "season": season,
                    "round": round_number,
                    "driver": driver,
                    "finish": float(position),
                }
                row.update({name: float(position) for name in FEATURES})
                rows.append(row)
    return pd.DataFrame(rows)


def test_walk_forward_trains_only_on_earlier_seasons(monkeypatch):
    features = _features()
    trained_on = []

    class Spy:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            trained_on.append(set(features.loc[X.index, "season"]))
            return self

        def predict(self, X):
            return np.arange(len(X), dtype=float)

    monkeypatch.setattr(model_backtest.lgb, "LGBMRegressor", Spy)

    result = model_backtest.walk_forward(features, first_test_season=2019)

    assert trained_on == [{2018}, {2018, 2019}]
    assert set(result["season"]) == {2019, 2020}

def test_residual_model_that_predicts_no_change_reproduces_the_grid(monkeypatch):
    features = _features()

    class Zero:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(model_backtest.lgb, "LGBMRegressor", Zero)

    result = model_backtest.walk_forward(features, first_test_season=2019, residual=True)

    assert (result["spearman"] == 1).all()  # grid order == finish order in this fixture

def test_walk_forward_uses_only_the_requested_features(monkeypatch):
    features = _features()
    seen = []

    class Spy:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            seen.append(list(X.columns))
            return self

        def predict(self, X):
            return np.zeros(len(X))

    monkeypatch.setattr(model_backtest.lgb, "LGBMRegressor", Spy)

    model_backtest.walk_forward(features, first_test_season=2019, feature_cols=["grid_clean"])

    assert seen and all(cols == ["grid_clean"] for cols in seen)