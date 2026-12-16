import pandas as pd

from apex import config
from apex.evaluate import baselines, compare, metrics, model_backtest, splits

PREDICTORS = {
    "grid": baselines.grid_baseline,
    "constructor_form": baselines.constructor_form_baseline,
}
METRICS = [("mae", False), ("spearman", True)]


def all_results() -> dict[str, pd.DataFrame]:
    table = pd.read_parquet(config.PROCESSED / "race_results.parquet")
    features = pd.read_parquet(config.PROCESSED / "features.parquet")
    results = {
        name: metrics.backtest(table, predict, first_season=2019)
        for name, predict in PREDICTORS.items()
    }
    results["lgbm"] = model_backtest.walk_forward(features, residual=False)
    results["lgbm_resid"] = model_backtest.walk_forward(features, residual=True)
    return results


def report(results: dict[str, pd.DataFrame], title: str) -> None:
    print(title)
    summary = pd.concat(
        {name: r.groupby("season")[["mae", "spearman"]].mean() for name, r in results.items()},
        axis=1,
    )
    print(summary.round(3))

    for model in ("lgbm", "lgbm_resid"):
        print(f"\n{model} vs grid (positive = {model} better)")
        for column, higher_is_better in METRICS:
            r = compare.paired_bootstrap(
                results["grid"], results[model], column, higher_is_better
            )
            print(
                f"{column:9s} {r['mean_improvement']:+.3f}  "
                f"95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
                f"better in {r['share_of_races_better']:.0%} of {r['races']} races"
            )


def main() -> int:
    dev = {name: splits.dev(r) for name, r in all_results().items()}
    report(dev, f"DEVELOPMENT SEASONS (2019-{splits.DEV_LAST_SEASON})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())