import pandas as pd

SPAN = 5
GAP_CAP = 10.0

BASE_FEATURES = [
    "driver_gap_ewm",
    "team_gap_ewm",
    "driver_vs_team_ewm",
    "last_gap",
    "history_n",
    "round",
    "weekends_in_era",
]


def _era(season: int) -> int:
    """Regulation eras: carried-over form is less reliable early in a new era."""
    if season < 2022:
        return 0
    return 1 if season < 2026 else 2


def add_form_features(data: pd.DataFrame) -> pd.DataFrame:
    """Add features that use only strictly earlier weekends (shift(1) before any average)."""
    t = data.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    t["_gap"] = t["quali_gap_pct"].clip(upper=GAP_CAP)
    t["_rel"] = t["_gap"] - t.groupby(["team_id", "season", "round"])["_gap"].transform("mean")

    by_driver = t.groupby("driver_id")
    t["driver_gap_ewm"] = by_driver["_gap"].transform(
        lambda s: s.shift(1).ewm(span=SPAN, min_periods=1).mean()
    )
    t["driver_vs_team_ewm"] = by_driver["_rel"].transform(
        lambda s: s.shift(1).ewm(span=SPAN, min_periods=1).mean()
    )
    t["last_gap"] = by_driver["_gap"].transform(lambda s: s.shift(1))
    t["history_n"] = by_driver.cumcount()

    team = (
        t.groupby(["team_id", "season", "round"], as_index=False)["_gap"]
        .mean()
        .rename(columns={"_gap": "_team_gap"})
        .sort_values(["season", "round"])
    )
    team["team_gap_ewm"] = team.groupby("team_id")["_team_gap"].transform(
        lambda s: s.shift(1).ewm(span=SPAN, min_periods=1).mean()
    )
    t = t.merge(
        team[["team_id", "season", "round", "team_gap_ewm"]],
        on=["team_id", "season", "round"],
        how="left",
    )

    weekends = t[["season", "round"]].drop_duplicates().sort_values(["season", "round"])
    weekends = weekends.reset_index(drop=True)
    weekends["weekends_in_era"] = weekends.groupby(weekends["season"].map(_era)).cumcount()
    t = t.merge(weekends, on=["season", "round"], how="left")

    return t.drop(columns=["_gap", "_rel"])
