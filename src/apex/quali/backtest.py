import argparse
from datetime import datetime, timezone

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

from apex import config
from apex.evaluate import compare, model_backtest, splits
from apex.quali.features import BASE_FEATURES, GAP_CAP

LOG = config.ROOT / "reports" / "holdout_log.txt"
STAGES = [0, 1, 2, 3]
SESSION_COLUMNS = {"FP1": "fp1_gap", "FP2": "fp2_gap", "FP3": "fp3_gap", "SQ": "sq_gap"}
SESSION_FEATURES = [
    "fp1_gap", "fp2_gap", "fp3_gap", "sq_gap", "fp_best_gap",
    "pace_gap", "team_pace_gap", "pace_vs_team", "pace_rank",
]
MIN_DRIVERS = 5
RIDGE_ALPHA = 20.0  # untuned: a mild penalty, not chosen by looking at results
FROZEN_MODEL = "ridge"  # chosen on 2019-2023 only, before the hold-out was scored


def feature_columns(stage: int) -> list[str]:
    return BASE_FEATURES if stage == 0 else BASE_FEATURES + SESSION_FEATURES


def stage_frame(data: pd.DataFrame, stage: int) -> pd.DataFrame:
    """Weekends that have at least `stage` sessions before qualifying, with only those visible.

    Stage k means "after the k-th session that finishes before qualifying".
    """
    out = data[data["n_pre_q"] >= stage].copy()
    if out.empty:
        return out
    visible = out["pre_q"].map(lambda s: s.split(",")[:stage] if stage else [])
    for code, column in SESSION_COLUMNS.items():
        hidden = ~visible.map(lambda v, c=code: c in v).astype(bool)
        out.loc[hidden, column] = np.nan
    out["fp_best_gap"] = out[["fp1_gap", "fp2_gap", "fp3_gap"]].min(axis=1)
    # Latest pace signal: sprint qualifying if it has happened, otherwise best practice lap
    out["pace_gap"] = out["sq_gap"].fillna(out["fp_best_gap"])
    out["team_pace_gap"] = out.groupby(["season", "round", "team_id"])["pace_gap"].transform("mean")
    out["pace_vs_team"] = out["pace_gap"] - out["team_pace_gap"]
    out["pace_rank"] = out.groupby(["season", "round"])["pace_gap"].rank()
    return out


def weekend_metrics(weekend: pd.DataFrame, score: pd.Series) -> dict:
    """Lower score = predicted to qualify higher. Ranks are taken among drivers present."""
    predicted = score.rank(method="first")
    actual = weekend["quali_pos"].rank(method="first")
    return {
        "mae": float((predicted - actual).abs().mean()),
        "spearman": float(predicted.corr(actual, method="spearman")),
    }


def _fill_back(score: pd.Series) -> pd.Series:
    return score.fillna(score.max() + 1 if score.notna().any() else 0)


def last_weekend(wk: pd.DataFrame) -> pd.Series:
    return _fill_back(wk["last_gap"])


def driver_form(wk: pd.DataFrame) -> pd.Series:
    return _fill_back(wk["driver_gap_ewm"])


def team_plus_driver(wk: pd.DataFrame) -> pd.Series:
    return _fill_back(wk["team_gap_ewm"] + wk["driver_vs_team_ewm"].fillna(0))


def practice_order(wk: pd.DataFrame) -> pd.Series:
    """Rank by the latest visible pace session: sprint qualifying, else best practice lap."""
    return _fill_back(wk["pace_gap"])


BASELINES = {
    "last_weekend": last_weekend,
    "driver_form": driver_form,
    "team_plus_driver": team_plus_driver,
}


def baseline_backtest(frame: pd.DataFrame, predict, first_test_season: int = 2019) -> pd.DataFrame:
    rows = []
    for (season, round_number), weekend in frame.groupby(["season", "round"]):
        if season < first_test_season:
            continue
        weekend = weekend.dropna(subset=["quali_pos"])
        if len(weekend) < MIN_DRIVERS:
            continue
        rows.append(
            {"season": season, "round": round_number, **weekend_metrics(weekend, predict(weekend))}
        )
    return pd.DataFrame(rows, columns=["season", "round", "mae", "spearman"])


def _lgbm():
    return lgb.LGBMRegressor(**model_backtest.PARAMS)


def _ridge():
    return make_pipeline(
        SimpleImputer(strategy="median", add_indicator=True, keep_empty_features=True),
        StandardScaler(),
        Ridge(alpha=RIDGE_ALPHA),
    )


FACTORIES = {"lgbm": _lgbm, "ridge": _ridge}
RESULT_COLUMNS = ["season", "round", "mae", "spearman"]


def walk_forward_models(
    data: pd.DataFrame, stage: int, factories: dict, first_test_season: int = 2019
) -> dict[str, pd.DataFrame]:
    """Predict each season with models trained only on earlier seasons.

    With two or more models, an "ensemble" (average of their predicted ranks) is added.
    """
    frame = stage_frame(data, stage)
    cols = feature_columns(stage)
    names = list(factories) + (["ensemble"] if len(factories) > 1 else [])
    rows = {name: [] for name in names}
    for season in sorted(frame["season"].unique()):
        if season < first_test_season:
            continue
        train = frame[frame["season"] < season].dropna(subset=["quali_gap_pct"])
        test = frame[frame["season"] == season]
        if train.empty:
            continue
        target = train["quali_gap_pct"].clip(upper=GAP_CAP)
        fitted = {name: make().fit(train[cols], target) for name, make in factories.items()}
        for round_number, weekend in test.groupby("round"):
            weekend = weekend.dropna(subset=["quali_pos"])
            if len(weekend) < MIN_DRIVERS:
                continue
            scores = {
                name: pd.Series(model.predict(weekend[cols]), index=weekend.index)
                for name, model in fitted.items()
            }
            if len(scores) > 1:
                scores["ensemble"] = sum(sc.rank() for sc in scores.values()) / len(scores)
            for name, score in scores.items():
                rows[name].append(
                    {"season": season, "round": round_number, **weekend_metrics(weekend, score)}
                )
    return {name: pd.DataFrame(r, columns=RESULT_COLUMNS) for name, r in rows.items()}


def walk_forward(
    data: pd.DataFrame, stage: int, first_test_season: int = 2019, params: dict | None = None
) -> pd.DataFrame:
    """Single LightGBM model, kept for tests and quick checks."""
    factory = {"model": lambda: lgb.LGBMRegressor(**(params or model_backtest.PARAMS))}
    return walk_forward_models(data, stage, factory, first_test_season)["model"]


def _print_comparison(base: pd.DataFrame, model: pd.DataFrame, label: str = "") -> None:
    for column, higher_is_better in (("spearman", True), ("mae", False)):
        r = compare.paired_bootstrap(base, model, column, higher_is_better)
        print(
            f"  {label:9s} {column:9s} {r['mean_improvement']:+.3f}  "
            f"95% CI [{r['ci_low']:+.3f}, {r['ci_high']:+.3f}]  "
            f"better in {r['share_of_races_better']:.0%} of {r['races']} weekends"
        )


def evaluate(data: pd.DataFrame, pick) -> dict[int, dict[str, pd.DataFrame]]:
    """Print every stage's results. `pick` keeps only the seasons being judged."""
    by_stage = {}
    for stage in STAGES:
        frame = stage_frame(data, stage)
        results = {name: baseline_backtest(frame, fn) for name, fn in BASELINES.items()}
        if stage >= 1:
            results["practice_order"] = baseline_backtest(frame, practice_order)
        baseline_names = list(results)
        models = walk_forward_models(data, stage, FACTORIES)
        results.update(models)
        results = {name: pick(r) for name, r in results.items()}
        by_stage[stage] = {name: results[name] for name in models}

        if results["lgbm"].empty:
            print(f"\nSTAGE S{stage}: no weekends in this period")
            continue
        summary = pd.DataFrame(
            {name: r[["mae", "spearman"]].mean() for name, r in results.items()}
        ).T.round(3)
        summary["weekends"] = [len(r) for r in results.values()]
        print(f"\nSTAGE S{stage}" + ("  (before any session)" if stage == 0 else ""))
        print(summary.to_string())
        best = summary.loc[baseline_names, "spearman"].idxmax()
        print(f"  vs best baseline ({best}); positive = model better")
        for name in models:
            _print_comparison(results[best], results[name], name)

    print(f"\n{FROZEN_MODEL}: what the extra sessions add over S0 (positive = later stage better)")
    for stage in STAGES[1:]:
        later, first = by_stage[stage][FROZEN_MODEL], by_stage[0][FROZEN_MODEL]
        if later.empty or first.empty:
            continue
        print(f" S{stage} vs S0")
        _print_comparison(first, later, FROZEN_MODEL)
    return by_stage


def main(argv=None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--holdout", action="store_true", help="score the protected seasons")
    args = parser.parse_args(argv)

    data = pd.read_parquet(config.PROCESSED / "quali_dataset.parquet")
    pick = splits.holdout if args.holdout else splits.dev
    print("HOLD-OUT SEASONS" if args.holdout else "DEVELOPMENT SEASONS (2019-2023)")
    by_stage = evaluate(data, pick)

    if args.holdout:
        parts = [
            f"S{stage}/{name}={r['spearman'].mean():.3f}"
            for stage, models in by_stage.items()
            for name, r in models.items()
            if not r.empty
        ]
        LOG.parent.mkdir(exist_ok=True)
        with LOG.open("a") as f:
            stamp = datetime.now(timezone.utc).isoformat()
            f.write(f"{stamp} quali (frozen model: {FROZEN_MODEL}) spearman: {', '.join(parts)}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
