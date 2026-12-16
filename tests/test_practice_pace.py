import pandas as pd
import pytest

from apex.processing import practice_pace


def _stint(driver, compound, times, stint=1, accurate=True):
    return pd.DataFrame(
        {
            "Driver": driver,
            "Stint": float(stint),
            "Compound": compound,
            "LapNumber": range(1, len(times) + 1),
            "LapTimeSeconds": times,
            "IsAccurate": accurate,
        }
    )


def _pace(*stints):
    result = practice_pace.long_run_pace(pd.concat(stints, ignore_index=True))
    return result.set_index("driver")["practice_pace_pct"]


def test_gap_is_relative_to_the_fastest_driver_on_the_same_compound():
    pace = _pace(_stint("A", "SOFT", [90.0] * 8), _stint("B", "SOFT", [90.9] * 8))

    assert pace["A"] == pytest.approx(0.0)
    assert pace["B"] == pytest.approx(1.0)


def test_short_stints_and_inaccurate_laps_are_ignored():
    pace = _pace(
        _stint("A", "SOFT", [90.0] * 8),
        _stint("B", "SOFT", [90.9] * 8),
        _stint("C", "SOFT", [85.0] * 5),  # too short
        _stint("D", "SOFT", [85.0] * 8, accurate=False),  # no clean laps
    )

    assert set(pace.index) == {"A", "B"}


def test_a_compound_run_by_only_one_driver_is_excluded():
    pace = _pace(
        _stint("A", "SOFT", [90.0] * 8),
        _stint("B", "SOFT", [90.9] * 8),
        _stint("A", "MEDIUM", [88.0] * 8, stint=2),  # nobody to compare against
    )

    assert pace["A"] == pytest.approx(0.0)

def _write(raw, session, round_number="03", usable=True):
    folder = raw / "2019" / round_number / session
    folder.mkdir(parents=True)
    laps = pd.concat(
        [_stint("A", "SOFT", [90.0] * 8), _stint("B", "SOFT", [90.9] * 8)], ignore_index=True
    )
    if not usable:
        laps = laps.drop(columns=["Stint", "IsAccurate"])
    laps.to_parquet(folder / "laps.parquet")


def test_falls_back_to_fp1_when_fp2_lacks_columns(tmp_path):
    _write(tmp_path, "FP2", usable=False)
    _write(tmp_path, "FP1")

    table, skipped = practice_pace.build_practice_pace(tmp_path)

    assert skipped == []
    assert set(table["driver"]) == {"A", "B"}


def test_weekend_with_no_usable_session_is_reported_as_skipped(tmp_path):
    _write(tmp_path, "FP2", round_number="03", usable=False)
    _write(tmp_path, "FP2", round_number="04")

    table, skipped = practice_pace.build_practice_pace(tmp_path)

    assert skipped == [(2019, 3)]
    assert set(table["round"]) == {4}