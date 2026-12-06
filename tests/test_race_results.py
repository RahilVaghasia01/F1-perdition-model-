import pandas as pd

from apex.processing import race_results


def _write(raw, season, round_number, session):
    folder = raw / str(season) / f"{round_number:02d}" / session
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "Abbreviation": ["VER", "HAM"],
            "DriverId": ["max_verstappen", "hamilton"],
            "TeamId": ["red_bull", "mercedes"],
            "TeamName": ["Red Bull Racing", "Mercedes"],
            "GridPosition": [1.0, 2.0],
            "Position": [1.0, 20.0],
            "ClassifiedPosition": ["1", "R"],
            "Status": ["Finished", "Engine"],
            "Points": [25.0, 0.0],
            "Laps": [57.0, 10.0],
        }
    ).to_parquet(folder / "results.parquet")


def test_builds_one_row_per_driver_per_race_and_ignores_other_sessions(tmp_path):
    _write(tmp_path, 2023, 1, "R")
    _write(tmp_path, 2023, 1, "FP1")  # must be ignored

    table = race_results.build_race_results(tmp_path)

    assert len(table) == 2
    assert set(table["season"]) == {2023}
    assert set(table["round"]) == {1}


def test_classified_flag_marks_retirements(tmp_path):
    _write(tmp_path, 2023, 1, "R")

    table = race_results.build_race_results(tmp_path)

    assert table["classified"].tolist() == [True, False]