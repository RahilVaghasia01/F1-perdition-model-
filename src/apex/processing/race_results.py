from pathlib import Path

import pandas as pd

from apex import config

COLUMNS = {
    "Abbreviation": "driver",
    "DriverId": "driver_id",
    "TeamId": "team_id",
    "TeamName": "team",
    "GridPosition": "grid",
    "Position": "finish",
    "ClassifiedPosition": "classified_position",
    "Status": "status",
    "Points": "points",
    "Laps": "laps",
}


def build_race_results(raw: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(raw.glob("*/*/R/results.parquet")):
        season = int(path.parents[2].name)
        round_number = int(path.parents[1].name)
        frame = pd.read_parquet(path)[list(COLUMNS)].rename(columns=COLUMNS)
        frame.insert(0, "season", season)
        frame.insert(1, "round", round_number)
        frames.append(frame)

    if not frames:
        raise FileNotFoundError(f"No race results found under {raw}")

    table = pd.concat(frames, ignore_index=True)
    table["classified"] = table["classified_position"].astype(str).str.isdigit()
    return table.sort_values(["season", "round", "finish"]).reset_index(drop=True)


def main() -> int:
    table = build_race_results(config.RAW)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.PROCESSED / "race_results.parquet", index=False)
    print(table.groupby("season")["round"].nunique())
    print(len(table), "rows")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())