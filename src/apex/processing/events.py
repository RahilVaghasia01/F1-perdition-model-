import pandas as pd
import tif1

from apex import config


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
        frames.append(
            pd.DataFrame(
                {
                    "season": season,
                    "round": schedule["RoundNumber"].astype(int),
                    "event": schedule["EventName"],
                    "circuit": normalize_circuits(schedule["Location"]),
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())