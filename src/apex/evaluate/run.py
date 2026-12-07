import pandas as pd

from apex import config
from apex.evaluate import baselines, metrics, model_backtest

PREDICTORS = {
    "grid": baselines.grid_baseline,
    "constructor_form": baselines.constructor_form_baseline,
}


def main() -> int:
    table = pd.read_parquet(config.PROCESSED / "race_results.parquet")
    features = pd.read_parquet(config.PROCESSED / "features.parquet")

    results = {
        name: metrics.backtest(table, predict, first_season=2019)
        for name, predict in PREDICTORS.items()
    }
    results["lightgbm"] = model_backtest.walk_forward(features, first_test_season=2019)

    summary = pd.concat(
        {name: r.groupby("season")[["mae", "spearman"]].mean() for name, r in results.items()},
        axis=1,
    )
    print(summary.round(3))
    print("\nOverall")
    overall = {name: r[["mae", "spearman"]].mean() for name, r in results.items()}
    print(pd.DataFrame(overall).round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())