import argparse
import logging
from collections.abc import Sequence

import pandas as pd
import tif1
from tqdm import tqdm

from apex import config
from apex.ingest import manifest

LOGGER = logging.getLogger(__name__)
SESSION_COLUMNS = ("Session1", "Session2", "Session3", "Session4", "Session5")
SCHEDULE_SESSION_CODES = {
    "practice 1": "FP1",
    "practice 2": "FP2",
    "practice 3": "FP3",
    "qualifying": "Q",
    "race": "R",
    "sprint": "S",
    "sprint qualifying": "SQ",
    "sprint shootout": "SQ",
}


def _scheduled_sessions(event) -> list[tuple[str, str]]:
    """Return (code, name-as-scheduled) pairs for one event."""
    sessions = []
    for column in SESSION_COLUMNS:
        name = event.get(column)
        if not isinstance(name, str) or not name.strip():
            continue
        code = SCHEDULE_SESSION_CODES.get(name.strip().casefold())
        if code is not None and all(code != c for c, _ in sessions):
            sessions.append((code, name.strip()))
    return sessions


def _to_pandas(frame) -> pd.DataFrame:
    return frame.to_pandas() if hasattr(frame, "to_pandas") else frame


def save(frame, season: int, round_number: int, session: str, name: str) -> None:
    output_dir = config.RAW / str(season) / f"{round_number:02d}" / session
    output_dir.mkdir(parents=True, exist_ok=True)
    _to_pandas(frame).to_parquet(output_dir / f"{name}.parquet", index=False)


def fetch_one(season: int, round_number: int, event_name: str, session_name: str, code: str) -> None:
    session = tif1.get_session(season, event_name, session_name)
    save(session.laps, season, round_number, code, "laps")  # required

    # Optional tables: not every session has them
    for table in ("results", "weather_data"):
        try:
            save(getattr(session, table), season, round_number, code, table.removesuffix("_data"))
        except Exception as exc:
            LOGGER.warning("No %s for %s R%s %s: %s", table, season, round_number, code, exc)


def fetch_season(season: int) -> None:
    schedule = tif1.get_event_schedule(season, include_testing=False)
    progress = manifest.load()

    for _, event in tqdm(schedule.iterrows(), total=len(schedule), desc=str(season)):
        round_number = int(event["RoundNumber"])
        event_name = event["EventName"]
        for code, session_name in _scheduled_sessions(event):
            if manifest.is_done(progress, season, round_number, code):
                continue
            try:
                fetch_one(season, round_number, event_name, session_name, code)
            except Exception as exc:
                LOGGER.warning("Skipping %s R%s %s: %s", season, round_number, code, exc)
                progress = manifest.record(progress, season, round_number, code, "missing")
                continue
            progress = manifest.record(progress, season, round_number, code, "ok")
            LOGGER.info("Saved %s R%s %s", season, round_number, code)


def run(seasons: Sequence[int]) -> None:
    for season in seasons:
        fetch_season(season)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Fetch F1 sessions to Parquet via tif1.")
    parser.add_argument("--season", type=int, action="append", required=True)
    args = parser.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    config.RAW.mkdir(parents=True, exist_ok=True)
    run(args.season)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())