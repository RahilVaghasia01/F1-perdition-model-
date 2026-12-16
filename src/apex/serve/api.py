import json
from functools import lru_cache

import pandas as pd
from fastapi import FastAPI, HTTPException

from apex import config

app = FastAPI(
    title="Apex F1 Predictions",
    version="0.1.0",
    description="Out-of-sample race outcome predictions (each season uses earlier seasons only).",
)

DRIVER_COLUMNS = [
    "predicted_position", "driver", "driver_id", "team_id", "grid_clean",
    "p_podium", "finish",
]


@lru_cache(maxsize=1)
def _predictions() -> pd.DataFrame:
    return pd.read_parquet(config.SERVED / "predictions.parquet")


def _load() -> pd.DataFrame:
    try:
        return _predictions()
    except FileNotFoundError:
        raise HTTPException(status_code=503, detail="Predictions have not been built yet") from None


def _records(frame: pd.DataFrame) -> list[dict]:
    return json.loads(frame.to_json(orient="records"))


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/races")
def races(season: int | None = None) -> list[dict]:
    df = _load()
    if season is not None:
        df = df[df["season"] == season]
    listing = df[["season", "round", "event"]].drop_duplicates().sort_values(["season", "round"])
    return _records(listing)


@app.get("/predictions/{season}/{round_number}")
def prediction(season: int, round_number: int) -> dict:
    df = _load()
    race = df[(df["season"] == season) & (df["round"] == round_number)]
    if race.empty:
        raise HTTPException(status_code=404, detail="No predictions for that race")
    race = race.sort_values("predicted_position")
    return {
        "season": season,
        "round": round_number,
        "event": str(race["event"].iloc[0]),
        "drivers": _records(race[DRIVER_COLUMNS]),
    }