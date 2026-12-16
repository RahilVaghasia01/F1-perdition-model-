import pandas as pd

from apex import config

QUALI_FEATURES = ["quali_gap_pct", "teammate_quali_gap_pct"]
CIRCUIT_FEATURES = ["circuit_abs_move", "circuit_dnf_rate", "driver_circuit_gain"]
PRACTICE_FEATURES = ["practice_pace_pct"]
FEATURES = (
    ["grid_clean", "driver_form", "driver_dnf_rate", "team_form"]
    + QUALI_FEATURES
    + CIRCUIT_FEATURES
    + PRACTICE_FEATURES
)
KEYS = ["season", "round", "driver", "driver_id", "team_id"]

SHRINK = 3  # pseudo-races pulling a sparse history toward the overall average


def _shrunk_history(frame, keys, column, prior):
    """Mean of earlier values within each group, pulled toward a prior."""
    prev_sum = (
        frame.groupby(keys)[column].transform(lambda s: s.shift(1).cumsum()).fillna(0)
    )
    prev_n = frame.groupby(keys).cumcount()
    return (prev_sum + SHRINK * prior) / (prev_n + SHRINK)


def _add_circuit_features(t: pd.DataFrame, events: pd.DataFrame) -> pd.DataFrame:
    t = t.merge(events[["season", "round", "circuit"]], on=["season", "round"], how="left")
    t["_abs_move"] = (t["grid_clean"] - t["finish"]).abs().where(t["classified"])
    t["_dnf"] = 1.0 - t["classified"].astype(float)

    race = (
        t.dropna(subset=["circuit"])
        .groupby(["season", "round", "circuit"], as_index=False)
        .agg(_abs_move=("_abs_move", "mean"), _dnf=("_dnf", "mean"))
        .sort_values(["season", "round"])
        .reset_index(drop=True)
    )
    prior_move = race["_abs_move"].expanding().mean().shift(1)
    prior_dnf = race["_dnf"].expanding().mean().shift(1)
    race["circuit_abs_move"] = _shrunk_history(race, ["circuit"], "_abs_move", prior_move)
    race["circuit_dnf_rate"] = _shrunk_history(race, ["circuit"], "_dnf", prior_dnf)
    t = t.merge(
        race[["season", "round", "circuit_abs_move", "circuit_dnf_rate"]],
        on=["season", "round"],
        how="left",
    )

    t["_gain"] = t["grid_clean"] - t["finish"]
    t["driver_circuit_gain"] = _shrunk_history(t, ["driver_id", "circuit"], "_gain", 0.0)
    return t

def build_features(
    table: pd.DataFrame,
    quali: pd.DataFrame | None = None,
    events: pd.DataFrame | None = None,
    practice: pd.DataFrame | None = None,
) -> pd.DataFrame:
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

    if quali is None:
        for name in QUALI_FEATURES:
            t[name] = float("nan")
    else:
        t = t.merge(quali, on=["season", "round", "driver_id"], how="left")

    if events is None:
        for name in CIRCUIT_FEATURES:
            t[name] = float("nan")
    else:
        t = _add_circuit_features(t, events)

    if practice is None:
        t["practice_pace_pct"] = float("nan")
    else:
        t = t.merge(practice, on=["season", "round", "driver"], how="left")

    return t[KEYS + ["finish", "classified"] + FEATURES]


def main() -> int:
    table = pd.read_parquet(config.PROCESSED / "race_results.parquet")
    quali = pd.read_parquet(config.PROCESSED / "quali_results.parquet")
    events = pd.read_parquet(config.PROCESSED / "events.parquet")
    practice = pd.read_parquet(config.PROCESSED / "practice_pace.parquet")
    features = build_features(table, quali, events, practice)
    features.to_parquet(config.PROCESSED / "features.parquet", index=False)
    print(features.shape)
    print(features[FEATURES].isna().mean().round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())