import numpy as np
import pandas as pd
import pytest

from apex.quali import backtest, dataset
from apex.quali.features import BASE_FEATURES, add_form_features


def _weekends(rounds=(1, 2, 3), season=2019):
    rows = []
    for round_number in rounds:
        for position, driver in enumerate(["a", "b", "c", "d", "e", "f"], start=1):
            rows.append(
                {
                    "season": season,
                    "round": round_number,
                    "driver": driver.upper(),
                    "driver_id": driver,
                    "team_id": f"t{(position + 1) // 2}",
                    "quali_gap_pct": float(position),
                    "quali_pos": float(position),
                }
            )
    return pd.DataFrame(rows)


def test_only_sessions_finished_before_qualifying_count():
    assert dataset.pre_q_sessions("FP1,FP2,FP3,Q,R") == ["FP1", "FP2", "FP3"]
    assert dataset.pre_q_sessions("FP1,SQ,S,Q,R") == ["FP1", "SQ"]  # 2024+ sprint weekend
    assert dataset.pre_q_sessions("FP1,Q,SQ,S,R") == ["FP1"]  # 2023: shootout is after Q
    assert dataset.pre_q_sessions("FP1,Q,FP2,S,R") == ["FP1"]  # 2021-22: FP2 is after Q
    assert dataset.pre_q_sessions("") == []


def test_practice_gap_is_relative_to_the_fastest_driver(tmp_path):
    folder = tmp_path / "2023" / "01" / "FP1"
    folder.mkdir(parents=True)
    pd.DataFrame(
        {
            "Driver": ["VER", "VER", "HAM", "LEC"],
            "LapTimeSeconds": [91.0, 90.0, 90.9, np.nan],
        }
    ).to_parquet(folder / "laps.parquet")

    gaps = dataset.build_practice_gaps(tmp_path).set_index("driver")

    assert gaps.loc["VER", "fp1_gap"] == pytest.approx(0.0)
    assert gaps.loc["HAM", "fp1_gap"] == pytest.approx((90.9 / 90.0 - 1) * 100)
    assert "LEC" not in gaps.index  # no valid lap
    assert gaps["fp2_gap"].isna().all()


def test_practice_files_without_lap_data_are_skipped(tmp_path):
    good = tmp_path / "2023" / "01" / "FP1"
    empty = tmp_path / "2023" / "02" / "FP1"
    good.mkdir(parents=True)
    empty.mkdir(parents=True)
    pd.DataFrame({"Driver": ["VER", "HAM"], "LapTimeSeconds": [90.0, 91.0]}).to_parquet(
        good / "laps.parquet"
    )
    pd.DataFrame().to_parquet(empty / "laps.parquet")

    gaps = dataset.build_practice_gaps(tmp_path)

    assert set(gaps["round"]) == {1}
    assert [p.parents[1].name for p in dataset.skipped_practice_files(tmp_path)] == ["02"]


def test_features_ignore_current_and_future_weekends():
    base = _weekends()
    altered = base.copy()
    altered.loc[altered["round"] >= 2, "quali_gap_pct"] = 9.0

    a = add_form_features(base)
    b = add_form_features(altered)

    early = a["round"] <= 2  # weekend 2 may only use weekend 1
    pd.testing.assert_frame_equal(
        a.loc[early, BASE_FEATURES].reset_index(drop=True),
        b.loc[early, BASE_FEATURES].reset_index(drop=True),
    )
    assert not a.loc[a["round"] == 3, "driver_gap_ewm"].equals(
        b.loc[b["round"] == 3, "driver_gap_ewm"]
    )


def test_first_weekend_has_no_history():
    features = add_form_features(_weekends())
    first = features[features["round"] == 1]
    assert first["driver_gap_ewm"].isna().all()
    assert first["team_gap_ewm"].isna().all()
    assert (first["history_n"] == 0).all()


def _staged():
    data = _weekends(rounds=(1, 2))
    data["pre_q"] = np.where(data["round"] == 1, "FP1,FP2,FP3", "FP1")
    data["n_pre_q"] = np.where(data["round"] == 1, 3, 1)
    for column in ("fp1_gap", "fp2_gap", "fp3_gap", "sq_gap"):
        data[column] = 1.0
    return data


def test_stage_frame_hides_sessions_that_have_not_happened_yet():
    data = _staged()

    stage1 = backtest.stage_frame(data, 1)
    stage2 = backtest.stage_frame(data, 2)

    assert set(stage1["round"]) == {1, 2}  # both weekends have a first session
    first = stage1[stage1["round"] == 1]
    assert first["fp1_gap"].notna().all()
    assert first["fp2_gap"].isna().all() and first["fp3_gap"].isna().all()
    assert first["sq_gap"].isna().all()  # no sprint qualifying before qualifying here
    assert set(stage2["round"]) == {1}  # weekend 2 only has one session before qualifying
    assert stage2["fp2_gap"].notna().all() and stage2["fp3_gap"].isna().all()


def test_stage_zero_sees_no_session_data():
    stage0 = backtest.stage_frame(_staged(), 0)

    assert len(stage0) == len(_staged())
    assert stage0[["fp1_gap", "fp2_gap", "fp3_gap", "sq_gap", "fp_best_gap"]].isna().all().all()


def test_perfect_ranking_scores_perfectly():
    weekend = _weekends(rounds=(1,))
    metrics = backtest.weekend_metrics(weekend, weekend["quali_gap_pct"])
    assert metrics == {"mae": 0.0, "spearman": 1.0}


def test_walk_forward_trains_only_on_earlier_seasons(monkeypatch):
    frames = [_weekends(rounds=(1, 2), season=s) for s in (2018, 2019, 2020)]
    data = pd.concat(frames, ignore_index=True)
    data["pre_q"] = ""
    data["n_pre_q"] = 0
    for column in ("fp1_gap", "fp2_gap", "fp3_gap", "sq_gap"):
        data[column] = np.nan
    for column in BASE_FEATURES:
        if column not in data:
            data[column] = 1.0
    trained_on = []

    class Spy:
        def __init__(self, **params):
            pass

        def fit(self, X, y):
            trained_on.append(set(data.loc[X.index, "season"]))
            return self

        def predict(self, X):
            return np.arange(len(X), dtype=float)

    monkeypatch.setattr(backtest.lgb, "LGBMRegressor", Spy)

    result = backtest.walk_forward(data, stage=0, first_test_season=2019)

    assert trained_on == [{2018}, {2018, 2019}]
    assert set(result["season"]) == {2019, 2020}


def test_team_level_pace_features_come_from_visible_sessions_only():
    data = _staged()
    data["fp1_gap"] = data["quali_pos"]  # a=1 ... f=6, teammates are (a,b), (c,d), (e,f)

    stage1 = backtest.stage_frame(data, 1)
    first = stage1[stage1["round"] == 1].set_index("driver")

    assert first.loc["A", "pace_gap"] == 1.0
    assert first.loc["A", "team_pace_gap"] == 1.5
    assert first.loc["A", "pace_vs_team"] == -0.5
    assert first.loc["F", "pace_rank"] == 6.0
    assert backtest.stage_frame(data, 0)["pace_gap"].isna().all()


def _modelling_data(seasons=(2018, 2019, 2020)):
    data = pd.concat([_weekends(rounds=(1, 2), season=s) for s in seasons], ignore_index=True)
    data["pre_q"] = ""
    data["n_pre_q"] = 0
    for column in ("fp1_gap", "fp2_gap", "fp3_gap", "sq_gap"):
        data[column] = np.nan
    for column in BASE_FEATURES:
        if column not in data:
            data[column] = data["quali_pos"]
    data.loc[data["driver"] == "A", "last_gap"] = np.nan  # exercise missing-value handling
    return data


def test_each_model_and_the_ensemble_are_scored():
    data = _modelling_data()

    results = backtest.walk_forward_models(data, 0, backtest.FACTORIES, first_test_season=2019)

    assert set(results) == {"lgbm", "ridge", "ensemble"}
    for name, frame in results.items():
        assert set(frame["season"]) == {2019, 2020}, name
        assert np.isfinite(frame["spearman"]).all(), name


def test_the_frozen_model_is_one_of_the_candidates():
    assert backtest.FROZEN_MODEL in backtest.FACTORIES
