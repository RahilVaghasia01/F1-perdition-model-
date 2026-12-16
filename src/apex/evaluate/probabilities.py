import lightgbm as lgb
import numpy as np
import pandas as pd

from apex.evaluate import model_backtest
from apex.features.build import FEATURES

EPS = 0.005
BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

TARGETS = {
    "podium": lambda f: (f["finish"] <= 3).astype(int),
    "dnf": lambda f: (~f["classified"].astype(bool)).astype(int),
}


def _slot(grid: pd.Series) -> pd.Series:
    return grid.round().clip(1, 20).astype(int)


def baseline_podium(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Historical podium rate for each starting slot."""
    y = TARGETS["podium"](train)
    rate = y.groupby(_slot(train["grid_clean"])).mean()
    p = _slot(test["grid_clean"]).map(rate).fillna(y.mean())
    return p.clip(EPS, 1 - EPS)


def baseline_dnf(train: pd.DataFrame, test: pd.DataFrame) -> pd.Series:
    """Overall historical DNF rate."""
    rate = TARGETS["dnf"](train).mean()
    return pd.Series(rate, index=test.index).clip(EPS, 1 - EPS)


BASELINES = {"podium": baseline_podium, "dnf": baseline_dnf}


def model_proba(train: pd.DataFrame, test: pd.DataFrame, target: str) -> pd.Series:
    clf = lgb.LGBMClassifier(**model_backtest.PARAMS)
    clf.fit(train[FEATURES], TARGETS[target](train))
    p = pd.Series(clf.predict_proba(test[FEATURES])[:, 1], index=test.index)
    return p.clip(EPS, 1 - EPS)


def walk_forward_proba(
    features: pd.DataFrame, target: str, first_test_season: int = 2019
) -> pd.DataFrame:
    """Driver-level out-of-sample probabilities from the model and the baseline."""
    parts = []
    for season in sorted(features["season"].unique()):
        if season < first_test_season:
            continue
        train = features[features["season"] < season].dropna(subset=["finish"])
        test = features[features["season"] == season].dropna(subset=["finish"])
        parts.append(
            pd.DataFrame(
                {
                    "season": season,
                    "round": test["round"],
                    "y": TARGETS[target](test),
                    "model": model_proba(train, test, target),
                    "baseline": BASELINES[target](train, test),
                }
            )
        )
    return pd.concat(parts, ignore_index=True)


def per_race_brier(preds: pd.DataFrame, column: str) -> pd.DataFrame:
    squared = (preds[column] - preds["y"]) ** 2
    return squared.groupby([preds["season"], preds["round"]]).mean().rename("brier").reset_index()


def log_loss(preds: pd.DataFrame, column: str) -> float:
    p, y = preds[column], preds["y"]
    return float(-(y * np.log(p) + (1 - y) * np.log(1 - p)).mean())


def calibration(preds: pd.DataFrame, column: str = "model") -> pd.DataFrame:
    bucket = pd.cut(preds[column], BINS)
    return (
        preds.groupby(bucket, observed=True)
        .agg(predicted=(column, "mean"), observed=("y", "mean"), n=("y", "size"))
        .reset_index(drop=True)
    )