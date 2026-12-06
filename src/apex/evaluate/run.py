import pandas as pd

from apex import config
from apex.evaluate import baselines, metrics

PREDICTORS = {
    "grid": baselines.grid_baseline,
    "constructor_form": baselines.constructor_form_baseline,
}


def main() -> int:
    table = pd.read_parquet(config.PROCESSED / "race_results.parquet")
    results = {
        name: metrics.backtest(table, predict, first_season=2019)
        for name, predict in PREDICTORS.items()
    }

    summary = pd.concat(
        {name: r.groupby("season")[["mae", "spearman"]].mean() for name, r in results.items()},
        axis=1,
    )
    print(summary.round(3))
    print("\nOverall")
    print(pd.DataFrame({name: r[["mae", "spearman"]].mean() for name, r in results.items()}).round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())