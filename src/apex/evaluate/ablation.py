import pandas as pd

from apex import config
from apex.evaluate import compare, model_backtest, splits
from apex.features.build import CIRCUIT_FEATURES, FEATURES, PRACTICE_FEATURES, QUALI_FEATURES

GROUPS = {
    "driver": ["driver_form", "driver_dnf_rate"],
    "team": ["team_form"],
    "quali": QUALI_FEATURES,
    "circuit": CIRCUIT_FEATURES,
    "practice": PRACTICE_FEATURES,
}


def main() -> int:
    features = pd.read_parquet(config.PROCESSED / "features.parquet")
    full = splits.dev(model_backtest.walk_forward(features, residual=True))

    variants = {"grid_only": ["grid_clean"]}
    for name, cols in GROUPS.items():
        variants[f"without_{name}"] = [c for c in FEATURES if c not in cols]

    rows = [{"variant": "full", "spearman": full["spearman"].mean(), "mae": full["mae"].mean()}]
    for name, cols in variants.items():
        result = splits.dev(
            model_backtest.walk_forward(features, residual=True, feature_cols=cols)
        )
        # positive = the full model is better, i.e. the removed features were helping
        diff = compare.paired_bootstrap(result, full, "spearman", higher_is_better=True)
        rows.append(
            {
                "variant": name,
                "spearman": result["spearman"].mean(),
                "mae": result["mae"].mean(),
                "full_minus_variant": diff["mean_improvement"],
                "ci_low": diff["ci_low"],
                "ci_high": diff["ci_high"],
            }
        )

    print(pd.DataFrame(rows).round(3).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())