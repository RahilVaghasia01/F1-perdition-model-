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
    features: pd.DataFrame,
    first_test_season: int = 2019,
    params: dict | None = None,
    residual: bool = False,
    feature_cols: list[str] | None = None,
) -> pd.DataFrame:
    """Train on seasons before N, predict season N. Never looks forward.

    residual=True trains on (finish - grid) and ranks by grid + predicted change.
    feature_cols restricts the model to a subset of FEATURES (default: all).
    """
    cols = feature_cols or FEATURES
    rows = []
    for season in sorted(features["season"].unique()):
        if season < first_test_season:
            continue
        train = features[features["season"] < season].dropna(subset=["finish"])
        test = features[features["season"] == season]

        target = train["finish"] - train["grid_clean"] if residual else train["finish"]
        model = lgb.LGBMRegressor(**(params or PARAMS))
        model.fit(train[cols], target)

        for round_number, race in test.groupby("round"):
            race = race.dropna(subset=["finish"])
            predicted = model.predict(race[cols])
            if residual:
                predicted = predicted + race["grid_clean"].to_numpy()
            score = pd.Series(predicted, index=race.index)
            rows.append(
                {"season": season, "round": round_number, **metrics.race_metrics(race, score)}
            )
    return pd.DataFrame(rows)