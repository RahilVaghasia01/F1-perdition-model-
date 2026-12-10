import pandas as pd

from apex import config
from apex.evaluate import baselines, compare, metrics, model_backtest

PREDICTORS = {
    "grid": baselines.grid_baseline,
    "constructor_form": baselines.constructor_form_baseline,
}
METRICS = [("mae", False), ("spearman", True)]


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

    print("\nlightgbm vs grid (positive = lightgbm better)")
    for column, higher_is_better in METRICS:
        r = compare.paired_bootstrap(
            results["grid"], results["lightgbm"], column, higher_is_better
        )
        print(
            f"{column:9s} {r['mean_improvement']:+.3f}  "
            f"95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
            f"better in {r['share_of_races_better']:.0%} of {r['races']} races"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())