import pandas as pd

from apex import config

FEATURES = ["grid_clean", "driver_form", "driver_dnf_rate", "team_form"]
KEYS = ["season", "round", "driver", "driver_id", "team_id"]


def build_features(table: pd.DataFrame) -> pd.DataFrame:
    """One row per driver per race. Features use only strictly earlier races."""
    t = table.sort_values(["season", "round", "driver_id"]).reset_index(drop=True)
    race = t.groupby(["season", "round"])

    # Known at lights-out: starting grid, pit-lane starts (0) go to the back
    grid = t["grid"].where(t["grid"] > 0)
    t["grid_clean"] = grid.fillna(race["grid"].transform("max") + 1)

    # Driver history, shifted so a race never sees itself
    by_driver = t.groupby("driver_id")
    t["driver_form"] = by_driver["finish"].transform(
        lambda s: s.shift(1).ewm(span=5, min_periods=1).mean()
    )
    t["driver_dnf_rate"] = by_driver["classified"].transform(
        lambda s: (1.0 - s.astype(float)).shift(1).rolling(10, min_periods=3).mean()
    )

    # Team history: team's mean finish per race, then shifted rolling mean
    team_race = (
        t.groupby(["team_id", "season", "round"], as_index=False)["finish"]
        .mean()
        .rename(columns={"finish": "team_finish"})
        .sort_values(["season", "round"])
    )
    team_race["team_form"] = team_race.groupby("team_id")["team_finish"].transform(
        lambda s: s.shift(1).rolling(5, min_periods=1).mean()
    )
    t = t.merge(
        team_race[["team_id", "season", "round", "team_form"]],
        on=["team_id", "season", "round"],
        how="left",
    )

    return t[KEYS + ["finish"] + FEATURES]


def main() -> int:
    table = pd.read_parquet(config.PROCESSED / "race_results.parquet")
    features = build_features(table)
    features.to_parquet(config.PROCESSED / "features.parquet", index=False)
    print(features.shape)
    print(features[FEATURES].isna().mean().round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())