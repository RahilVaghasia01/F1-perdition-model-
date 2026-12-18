import pandas as pd
import tif1

from apex import config
from apex.ingest.fetch_sessions import _scheduled_sessions

CIRCUIT_ALIASES = {
    "Monte Carlo": "Monaco",
    "Miami Gardens": "Miami",
    "Marina Bay": "Singapore",
    "Yas Island": "Yas Marina",
}


def normalize_circuits(names: pd.Series) -> pd.Series:
    return names.str.strip().replace(CIRCUIT_ALIASES)


def build_events(seasons) -> pd.DataFrame:
    frames = []
    for season in seasons:
        schedule = tif1.get_event_schedule(season, include_testing=False)
        codes = [
            ",".join(code for code, _ in _scheduled_sessions(row))
            for _, row in schedule.iterrows()
        ]
        frames.append(
            pd.DataFrame(
                {
                    "season": season,
                    "round": schedule["RoundNumber"].astype(int),
                    "event": schedule["EventName"],
                    "circuit": normalize_circuits(schedule["Location"]),
                    "session_codes": pd.Series(codes, index=schedule.index),
                }
            )
        )
    return pd.concat(frames, ignore_index=True)


def main() -> int:
    races = pd.read_parquet(config.PROCESSED / "race_results.parquet")
    events = build_events(sorted(races["season"].unique()))
    events.to_parquet(config.PROCESSED / "events.parquet", index=False)
    print(len(events), "events")
    print(events.groupby("circuit").size().sort_values())
    print(events["session_codes"].value_counts())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
