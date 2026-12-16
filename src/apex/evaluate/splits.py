import pandas as pd

DEV_LAST_SEASON = 2023


def dev(results: pd.DataFrame) -> pd.DataFrame:
    return results[results["season"] <= DEV_LAST_SEASON]


def holdout(results: pd.DataFrame) -> pd.DataFrame:
    return results[results["season"] > DEV_LAST_SEASON]