import pandas as pd

from apex.features.build import FEATURES, build_features


def _table():
    rows = []
    for round_number in (1, 2, 3):
        for driver, team, grid, finish in [("AAA", "t1", 1.0, 1.0), ("BBB", "t2", 2.0, 2.0)]:
            rows.append(
                {
                    "season": 2019, "round": round_number, "driver": driver,
                    "driver_id": driver.lower(), "team_id": team, "team": team,
                    "grid": grid, "finish": finish, "classified": True,
                }
            )
    return pd.DataFrame(rows)


def test_features_ignore_current_and_future_results():
    base = _table()
    altered = base.copy()
    late = altered["round"] >= 2
    altered.loc[late, "finish"] = 20.0
    altered.loc[late, "classified"] = False

    a = build_features(base)
    b = build_features(altered)

    early = a["round"] <= 2  # race 2's features may only use race 1
    pd.testing.assert_frame_equal(
        a.loc[early, FEATURES].reset_index(drop=True),
        b.loc[early, FEATURES].reset_index(drop=True),
    )
    # sanity check: race 3 does use race 2, so it must differ
    assert not a.loc[~early, "driver_form"].equals(b.loc[~early, "driver_form"])


def test_first_race_has_no_history():
    features = build_features(_table())
    first = features[features["round"] == 1]
    assert first["driver_form"].isna().all()
    assert first["team_form"].isna().all()


def test_pit_lane_start_goes_to_the_back():
    table = _table()
    table.loc[(table["round"] == 1) & (table["driver"] == "AAA"), "grid"] = 0.0
    features = build_features(table)
    first = features[features["round"] == 1].set_index("driver")
    assert first.loc["AAA", "grid_clean"] == 3.0

def test_quali_features_are_joined_per_driver():
    quali = pd.DataFrame(
        {
            "season": [2019, 2019],
            "round": [1, 1],
            "driver_id": ["aaa", "bbb"],
            "quali_gap_pct": [0.0, 1.5],
            "teammate_quali_gap_pct": [-0.5, 0.5],
        }
    )

    features = build_features(_table(), quali)

    first = features[features["round"] == 1].set_index("driver")
    assert first.loc["BBB", "quali_gap_pct"] == 1.5
    assert features[features["round"] == 2]["quali_gap_pct"].isna().all()

def test_circuit_features_ignore_current_and_future_results():
    events = pd.DataFrame(
        {"season": [2019] * 3, "round": [1, 2, 3], "circuit": ["x"] * 3}
    )
    base = _table()
    altered = base.copy()
    late = altered["round"] >= 2
    altered.loc[late, "finish"] = 20.0
    altered.loc[late, "classified"] = False

    a = build_features(base, events=events)
    b = build_features(altered, events=events)

    circuit = ["circuit_abs_move", "circuit_dnf_rate", "driver_circuit_gain"]
    early = a["round"] <= 2  # race 2 may only use race 1
    pd.testing.assert_frame_equal(
        a.loc[early, circuit].reset_index(drop=True),
        b.loc[early, circuit].reset_index(drop=True),
    )
    # race 3 does see race 2, so it must differ
    assert not a.loc[~early, "circuit_dnf_rate"].equals(b.loc[~early, "circuit_dnf_rate"])

def test_practice_pace_is_joined_without_duplicating_rows():
    practice = pd.DataFrame(
        {"season": [2019], "round": [1], "driver": ["BBB"], "practice_pace_pct": [0.7]}
    )

    features = build_features(_table(), practice=practice)

    assert len(features) == len(_table())
    first = features[features["round"] == 1].set_index("driver")
    assert first.loc["BBB", "practice_pace_pct"] == 0.7
    assert pd.isna(first.loc["AAA", "practice_pace_pct"])