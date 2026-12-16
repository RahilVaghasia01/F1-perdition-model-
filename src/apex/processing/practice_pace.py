from pathlib import Path

import pandas as pd

from apex import config

import pyarrow.parquet as pq

MIN_LONG_RUN_LAPS = 8
MIN_DRIVERS_PER_COMPOUND = 2
LAP_COLUMNS = ["Driver", "Stint", "Compound", "LapNumber", "LapTimeSeconds", "IsAccurate"]


def long_run_pace(laps: pd.DataFrame) -> pd.DataFrame:
    """Per driver: mean % gap to the fastest long-run median on each compound."""
    clean = laps[laps["IsAccurate"].fillna(False).astype(bool) & laps["LapTimeSeconds"].notna()]
    stints = clean.groupby(["Driver", "Stint", "Compound"], as_index=False).agg(
        laps=("LapNumber", "count"), median=("LapTimeSeconds", "median")
    )
    runs = stints[stints["laps"] >= MIN_LONG_RUN_LAPS].copy()

    drivers_on_compound = runs.groupby("Compound")["Driver"].transform("nunique")
    runs = runs[drivers_on_compound >= MIN_DRIVERS_PER_COMPOUND]

    fastest = runs.groupby("Compound")["median"].transform("min")
    runs["gap_pct"] = (runs["median"] / fastest - 1) * 100
    pace = runs.groupby("Driver", as_index=False)["gap_pct"].mean()
    return pace.rename(columns={"Driver": "driver", "gap_pct": "practice_pace_pct"})


def _usable(path: Path) -> bool:
    return set(LAP_COLUMNS) <= set(pq.read_schema(path).names)


def build_practice_pace(raw: Path) -> tuple[pd.DataFrame, list[tuple[int, int]]]:
    """One session per weekend: FP2 if usable, else FP1. Returns (table, skipped weekends)."""
    weekends: dict[tuple[int, int], list[Path]] = {}
    for session in ("FP2", "FP1"):  # preference order
        for path in sorted(raw.glob(f"*/*/{session}/laps.parquet")):
            key = (int(path.parents[2].name), int(path.parents[1].name))
            weekends.setdefault(key, []).append(path)

    frames, skipped = [], []
    for (season, round_number), paths in sorted(weekends.items()):
        path = next((p for p in paths if _usable(p)), None)
        if path is None:
            skipped.append((season, round_number))
            continue
        pace = long_run_pace(pd.read_parquet(path, columns=LAP_COLUMNS))
        pace.insert(0, "season", season)
        pace.insert(1, "round", round_number)
        frames.append(pace)

    if not frames:
        raise FileNotFoundError(f"No usable practice laps found under {raw}")
    return pd.concat(frames, ignore_index=True), skipped


def main() -> int:
    table, skipped = build_practice_pace(config.RAW)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.PROCESSED / "practice_pace.parquet", index=False)

    per_race = table.groupby(["season", "round"]).size()
    print(len(table), "driver rows across", len(per_race), "races")
    print(len(skipped), "weekends skipped (no usable practice laps):", skipped)
    print(table.groupby("season")["round"].nunique().rename("races_with_pace"))
    print(per_race.describe().round(1))
    print(table["practice_pace_pct"].describe().round(2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())