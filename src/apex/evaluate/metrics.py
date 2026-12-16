import pandas as pd

# Columns that only exist once the race is over. A predictor never sees these.
LEAKY_COLUMNS = ["finish", "classified_position", "status", "points", "laps", "classified"]


def race_metrics(race: pd.DataFrame, score: pd.Series) -> dict:
    """Compare a predicted ordering (lower score = better) with the real finish."""
    predicted_position = score.rank(method="first")
    actual = race["finish"]
    return {
        "mae": (predicted_position - actual).abs().mean(),
        "spearman": predicted_position.corr(actual, method="spearman"),
    }


def backtest(table: pd.DataFrame, predict, first_season: int) -> pd.DataFrame:
    """Walk forward through races in order.

    predict(race, history) -> Series of scores aligned with race.index
    """
    rows = []
    for (season, round_number), race in table.groupby(["season", "round"]):
        if season < first_season:
            continue
        race = race.dropna(subset=["finish"])
        history = table[
            (table["season"] < season)
            | ((table["season"] == season) & (table["round"] < round_number))
        ]
        visible = race.drop(columns=LEAKY_COLUMNS)
        score = predict(visible, history)
        rows.append({"season": season, "round": round_number, **race_metrics(race, score)})
    return pd.DataFrame(rows)