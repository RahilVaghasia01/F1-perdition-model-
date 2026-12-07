import lightgbm as lgb
import pandas as pd

from apex.evaluate import metrics
from apex.features.build import FEATURES

PARAMS = {
    "n_estimators": 200,
    "learning_rate": 0.03,
    "num_leaves": 8,
    "min_child_samples": 20,
    "subsample": 0.8,
    "subsample_freq": 1,
    "colsample_bytree": 0.8,
    "reg_lambda": 5.0,
    "random_state": 0,
    "verbose": -1,
}


def walk_forward(
    features: pd.DataFrame, first_test_season: int = 2019, params: dict | None = None
) -> pd.DataFrame:
    """Train on seasons before N, predict season N. Never looks forward."""
    rows = []
    for season in sorted(features["season"].unique()):
        if season < first_test_season:
            continue
        train = features[features["season"] < season].dropna(subset=["finish"])
        test = features[features["season"] == season]

        model = lgb.LGBMRegressor(**(params or PARAMS))
        model.fit(train[FEATURES], train["finish"])

        for round_number, race in test.groupby("round"):
            race = race.dropna(subset=["finish"])
            score = pd.Series(model.predict(race[FEATURES]), index=race.index)
            rows.append(
                {"season": season, "round": round_number, **metrics.race_metrics(race, score)}
            )
    return pd.DataFrame(rows)