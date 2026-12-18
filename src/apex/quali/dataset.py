from pathlib import Path

import pandas as pd
import pyarrow.parquet as pq

from apex import config
from apex.quali.features import add_form_features

SEGMENTS = ["Q1", "Q2", "Q3"]
PRACTICE = ["FP1", "FP2", "FP3"]
PRE_Q_CODES = {"FP1", "FP2", "FP3", "SQ"}
PRACTICE_GAP_CAP = 15.0


def _seconds(column: pd.Series) -> pd.Series:
    """Lap times as seconds. A segment with no times at all can be stored as all-NaT dates."""
    if pd.api.types.is_datetime64_any_dtype(column):
        return pd.Series(float("nan"), index=column.index)
    return pd.to_timedelta(column).dt.total_seconds()


def _best_seconds(frame: pd.DataFrame) -> pd.Series:
    """Fastest lap time across the qualifying segments that exist in the results."""
    columns = [c for c in SEGMENTS if c in frame.columns]
    if not columns:
        return pd.Series(float("nan"), index=frame.index)
    times = pd.concat([_seconds(frame[c]) for c in columns], axis=1)
    return times.min(axis=1)


def _gap_pct(best: pd.Series, keys: list[pd.Series]) -> pd.Series:
    fastest = best.groupby(keys).transform("min")
    return (best / fastest - 1) * 100


def build_quali_table(raw: Path) -> pd.DataFrame:
    """One row per driver per weekend, from the main qualifying session."""
    frames = []
    for path in sorted(raw.glob("*/*/Q/results.parquet")):
        frame = pd.read_parquet(path)
        frames.append(
            pd.DataFrame(
                {
                    "season": int(path.parents[2].name),
                    "round": int(path.parents[1].name),
                    "driver": frame["Abbreviation"].astype(str),
                    "driver_id": frame["DriverId"].astype(str),
                    "team_id": frame["TeamId"].astype(str),
                    "quali_best": _best_seconds(frame),
                    "quali_pos": pd.to_numeric(frame["Position"], errors="coerce"),
                }
            )
        )
    if not frames:
        raise FileNotFoundError(f"No qualifying results found under {raw}")

    table = pd.concat(frames, ignore_index=True)
    keys = [table["season"], table["round"]]
    table["quali_gap_pct"] = _gap_pct(table["quali_best"], keys)
    fallback = table.groupby(["season", "round"])["quali_best"].rank(method="first")
    table["quali_pos"] = table["quali_pos"].fillna(fallback)
    return table.drop(columns="quali_best")


def _has_laps(path: Path) -> bool:
    """Some sessions were saved with no lap table at all (cancelled or unpublished)."""
    return {"Driver", "LapTimeSeconds"} <= set(pq.read_schema(path).names)


def skipped_practice_files(raw: Path) -> list[Path]:
    files = [p for s in PRACTICE for p in sorted(raw.glob(f"*/*/{s}/laps.parquet"))]
    return [p for p in files if not _has_laps(p)]


def build_practice_gaps(raw: Path) -> pd.DataFrame:
    """Each driver's best lap as a % gap to the fastest driver, per practice session."""
    frames = []
    for session in PRACTICE:
        for path in sorted(raw.glob(f"*/*/{session}/laps.parquet")):
            if not _has_laps(path):
                continue
            laps = pd.read_parquet(path, columns=["Driver", "LapTimeSeconds"])
            laps["Driver"] = laps["Driver"].astype(str)
            best = laps.dropna(subset=["LapTimeSeconds"]).groupby("Driver")["LapTimeSeconds"].min()
            if best.empty:
                continue
            gap = ((best / best.min() - 1) * 100).clip(upper=PRACTICE_GAP_CAP)
            frames.append(
                pd.DataFrame(
                    {
                        "season": int(path.parents[2].name),
                        "round": int(path.parents[1].name),
                        "session": session,
                        "driver": gap.index.astype(str),
                        "gap": gap.to_numpy(),
                    }
                )
            )
    if not frames:
        return pd.DataFrame(columns=["season", "round", "driver", "fp1_gap", "fp2_gap", "fp3_gap"])

    wide = pd.concat(frames, ignore_index=True).pivot_table(
        index=["season", "round", "driver"], columns="session", values="gap"
    )
    wide.columns.name = None
    wide = wide.reindex(columns=PRACTICE).reset_index()
    return wide.rename(columns={"FP1": "fp1_gap", "FP2": "fp2_gap", "FP3": "fp3_gap"})


def build_sq_gaps(raw: Path) -> pd.DataFrame:
    """Sprint qualifying gap to the session's fastest driver (only usable if held before Q)."""
    frames = []
    for path in sorted(raw.glob("*/*/SQ/results.parquet")):
        frame = pd.read_parquet(path)
        best = _best_seconds(frame)
        gap = ((best / best.min() - 1) * 100).clip(upper=PRACTICE_GAP_CAP)
        frames.append(
            pd.DataFrame(
                {
                    "season": int(path.parents[2].name),
                    "round": int(path.parents[1].name),
                    "driver": frame["Abbreviation"].astype(str),
                    "sq_gap": gap,
                }
            )
        )
    if not frames:
        return pd.DataFrame(columns=["season", "round", "driver", "sq_gap"])
    return pd.concat(frames, ignore_index=True)


def pre_q_sessions(session_codes: str) -> list[str]:
    """Practice and sprint-qualifying sessions that finish before main qualifying starts.

    Session order differs by year: on 2021 to 2023 sprint weekends, some of these sessions
    are held AFTER qualifying, and using them would leak the future.
    """
    order = [c for c in session_codes.split(",") if c]
    if "Q" not in order:
        return []
    return [c for c in order[: order.index("Q")] if c in PRE_Q_CODES]


def build_dataset(raw: Path, events: pd.DataFrame) -> pd.DataFrame:
    keys = ["season", "round", "driver"]
    data = build_quali_table(raw)
    data = data.merge(build_practice_gaps(raw), on=keys, how="left")
    data = data.merge(build_sq_gaps(raw), on=keys, how="left")
    codes = events[["season", "round", "session_codes"]].drop_duplicates(["season", "round"])
    data = data.merge(codes, on=["season", "round"], how="left")
    data["pre_q"] = data["session_codes"].fillna("").map(lambda s: ",".join(pre_q_sessions(s)))
    data["n_pre_q"] = data["pre_q"].map(lambda s: len([c for c in s.split(",") if c]))
    return data.drop(columns="session_codes")


def main() -> int:
    events = pd.read_parquet(config.PROCESSED / "events.parquet")
    data = add_form_features(build_dataset(config.RAW, events))
    data.to_parquet(config.PROCESSED / "quali_dataset.parquet", index=False)

    weekends = data[["season", "round", "n_pre_q"]].drop_duplicates()
    print(len(data), "driver rows across", len(weekends), "weekends")
    print("weekends by number of sessions before qualifying:")
    print(weekends["n_pre_q"].value_counts().sort_index().to_string())
    skipped = skipped_practice_files(config.RAW)
    print(len(skipped), "practice files skipped (no lap data):")
    for path in skipped[:10]:
        print("  ", path.parents[2].name, path.parents[1].name, path.parent.name)
    print("missing rate:")
    print(data[["quali_gap_pct", "fp1_gap", "fp2_gap", "fp3_gap", "sq_gap"]].isna().mean().round(3))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
