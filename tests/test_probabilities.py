import numpy as np
import pandas as pd
import pytest

from apex.evaluate import probabilities
from apex.features.build import FEATURES


def _features():
    rows = []
    for season in (2018, 2019, 2020):
        for round_number in (1, 2):
            for position, driver in enumerate(["a", "b", "c", "d", "e"], start=1):
                row = {
                    "season": season,
                    "round": round_number,
                    "driver": driver,
                    "finish": float(position),
                    "classified": position != 5,
                }
                row.update({name: float(position) for name in FEATURES})
                rows.append(row)
    return pd.DataFrame(rows)


def test_podium_baseline_uses_the_grid_slot_rate():
    test = pd.DataFrame({"grid_clean": [1.0, 5.0]})

    p = probabilities.baseline_podium(_features(), test)

    assert p.iloc[0] == pytest.approx(1 - probabilities.EPS)
    assert p.iloc[1] == pytest.approx(probabilities.EPS)


def test_dnf_baseline_is_the_training_rate():
    p = probabilities.baseline_dnf(_features(), pd.DataFrame({"grid_clean": [1.0, 2.0]}))

    assert p.tolist() == pytest.approx([0.2, 0.2])


def test_walk_forward_proba_trains_only_on_earlier_seasons(monkeypatch):
    features = _features()
    trained_on = []

    class Spy:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            trained_on.append(set(features.loc[X.index, "season"]))
            return self

        def predict_proba(self, X):
            return np.full((len(X), 2), 0.5)

    monkeypatch.setattr(probabilities.lgb, "LGBMClassifier", Spy)

    result = probabilities.walk_forward_proba(features, "podium", first_test_season=2019)

    assert trained_on == [{2018}, {2018, 2019}]
    assert set(result["season"]) == {2019, 2020}


def test_per_race_brier_is_zero_for_perfect_and_a_quarter_for_coin_flips():
    preds = pd.DataFrame(
        {"season": 2019, "round": 1, "y": [1, 0, 0, 1], "perfect": [1.0, 0.0, 0.0, 1.0],
         "flip": 0.5}
    )

    assert probabilities.per_race_brier(preds, "perfect")["brier"].iloc[0] == 0
    assert probabilities.per_race_brier(preds, "flip")["brier"].iloc[0] == pytest.approx(0.25)