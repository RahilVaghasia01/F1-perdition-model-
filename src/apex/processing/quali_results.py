from pathlib import Path

import pandas as pd

from apex import config

SEGMENTS = ["Q1", "Q2", "Q3"]


def build_quali_results(raw: Path) -> pd.DataFrame:
    frames = []
    for path in sorted(raw.glob("*/*/Q/results.parquet")):
        frame = pd.read_parquet(path)
        seconds = pd.concat(
            [pd.to_timedelta(frame[c]).dt.total_seconds() for c in SEGMENTS], axis=1
        )
        frames.append(
            pd.DataFrame(
                {
                    "season": int(path.parents[2].name),
                    "round": int(path.parents[1].name),
                    "driver_id": frame["DriverId"],
                    "team_id": frame["TeamId"],
                    "quali_best": seconds.min(axis=1),
                }
            )
        )

    if not frames:
        raise FileNotFoundError(f"No qualifying results found under {raw}")

    table = pd.concat(frames, ignore_index=True)

    pole = table.groupby(["season", "round"])["quali_best"].transform("min")
    table["quali_gap_pct"] = (table["quali_best"] / pole - 1) * 100

    team = table.groupby(["season", "round", "team_id"])["quali_best"]
    count = team.transform("count")
    others = (team.transform("sum") - table["quali_best"]) / (count - 1).where(count > 1)
    table["teammate_quali_gap_pct"] = (table["quali_best"] / others - 1) * 100

    return table[["season", "round", "driver_id", "quali_gap_pct", "teammate_quali_gap_pct"]]


def main() -> int:
    table = build_quali_results(config.RAW)
    config.PROCESSED.mkdir(parents=True, exist_ok=True)
    table.to_parquet(config.PROCESSED / "quali_results.parquet", index=False)
    print(len(table), "rows")
    print(table[["quali_gap_pct", "teammate_quali_gap_pct"]].isna().mean().round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())