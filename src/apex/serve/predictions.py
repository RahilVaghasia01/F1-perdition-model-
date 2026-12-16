import lightgbm as lgb
import pandas as pd

from apex import config
from apex.evaluate import model_backtest, probabilities
from apex.features.build import FEATURES

COLUMNS = [
    "season", "round", "event", "driver", "driver_id", "team_id", "grid_clean",
    "predicted_position", "p_podium", "finish",
]


def build_predictions(
    features: pd.DataFrame, events: pd.DataFrame, first_test_season: int = 2019
) -> pd.DataFrame:
    """Each season is predicted by models trained only on earlier seasons."""
    parts = []
    for season in sorted(features["season"].unique()):
        if season < first_test_season:
            continue
        train = features[features["season"] < season].dropna(subset=["finish"])
        test = features[features["season"] == season].copy()

        reg = lgb.LGBMRegressor(**model_backtest.PARAMS)
        reg.fit(train[FEATURES], train["finish"] - train["grid_clean"])
        test["score"] = reg.predict(test[FEATURES]) + test["grid_clean"].to_numpy()
        test["predicted_position"] = (
            test.groupby("round")["score"].rank(method="first").astype(int)
        )
        test["p_podium"] = probabilities.model_proba(train, test, "podium")
        parts.append(test)

    table = pd.concat(parts, ignore_index=True)
    table = table.merge(events[["season", "round", "event"]], on=["season", "round"], how="left")
    table["event"] = table["event"].fillna("Round " + table["round"].astype(str))
    return table[COLUMNS]


def main() -> int:
    features = pd.read_parquet(config.PROCESSED / "features.parquet")
    events = pd.read_parquet(config.PROCESSED / "events.parquet")
    table = build_predictions(features, events)
    config.SERVED.mkdir(exist_ok=True)
    table.to_parquet(config.SERVED / "predictions.parquet", index=False)
    print(len(table), "predictions for", table.groupby(["season", "round"]).ngroups, "races")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())