import tempfile
from pathlib import Path

import pandas as pd

from apex import config

MANIFEST = config.MANIFEST
KEY_COLUMNS = ["season", "round", "session"]
COLUMNS = [*KEY_COLUMNS, "status", "fetched_at"]


def load() -> pd.DataFrame:
    if not MANIFEST.exists():
        return pd.DataFrame(columns=COLUMNS)

    frame = pd.read_parquet(MANIFEST)
    missing_columns = set(COLUMNS).difference(frame.columns)
    if missing_columns:
        raise ValueError(
            f"Manifest {MANIFEST} is missing required columns: {sorted(missing_columns)}"
        )
    return frame[COLUMNS]


def record(
    frame: pd.DataFrame,
    season: int,
    round_number: int,
    session: str,
    status: str,
) -> pd.DataFrame:
    key = (frame["season"] == season) & (frame["round"] == round_number) & (
        frame["session"] == session
    )
    remaining = frame.loc[~key, COLUMNS]
    entry = pd.DataFrame(
        [
            {
                "season": season,
                "round": round_number,
                "session": session,
                "status": status,
                "fetched_at": pd.Timestamp.now(tz="UTC"),
            }
        ],
        columns=COLUMNS,
    )
    updated = entry if remaining.empty else pd.concat([remaining, entry], ignore_index=True)
    save(updated)
    return updated


def is_done(frame: pd.DataFrame, season: int, round_number: int, session: str) -> bool:
    match = (
        (frame["season"] == season)
        & (frame["round"] == round_number)
        & (frame["session"] == session)
    )
    return bool((frame.loc[match, "status"] == "ok").any())


def save(frame: pd.DataFrame) -> None:
    MANIFEST.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        dir=MANIFEST.parent, prefix=".manifest-", suffix=".parquet", delete=False
    ) as temporary:
        temporary_path = Path(temporary.name)

    try:
        frame[COLUMNS].to_parquet(temporary_path, index=False)
        temporary_path.replace(MANIFEST)
    finally:
        temporary_path.unlink(missing_ok=True)
