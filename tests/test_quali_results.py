import pandas as pd
import pytest

from apex.processing import quali_results


def _write(raw):
    folder = raw / "2023" / "01" / "Q"
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "DriverId": ["a", "b", "c"],
            "TeamId": ["t1", "t1", "t2"],
            "Q1": pd.to_timedelta([90.0, 91.0, 92.0], unit="s"),
            "Q2": pd.to_timedelta([89.0, None, None], unit="s"),
            "Q3": pd.to_timedelta([88.0, None, None], unit="s"),
        }
    ).to_parquet(folder / "results.parquet")


def test_gap_to_pole_uses_each_drivers_best_time(tmp_path):
    _write(tmp_path)
    table = quali_results.build_quali_results(tmp_path).set_index("driver_id")

    assert table.loc["a", "quali_gap_pct"] == 0
    assert table.loc["b", "quali_gap_pct"] == pytest.approx((91 / 88 - 1) * 100)


def test_teammate_gap_is_signed_and_missing_without_a_teammate(tmp_path):
    _write(tmp_path)
    table = quali_results.build_quali_results(tmp_path).set_index("driver_id")

    assert table.loc["a", "teammate_quali_gap_pct"] == pytest.approx((88 / 91 - 1) * 100)
    assert table.loc["b", "teammate_quali_gap_pct"] == pytest.approx((91 / 88 - 1) * 100)
    assert pd.isna(table.loc["c", "teammate_quali_gap_pct"])