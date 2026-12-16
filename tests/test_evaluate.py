import pandas as pd

from apex.evaluate import baselines, metrics


def _table():
    rows = []
    for round_number in (1, 2, 3):
        for position, driver in enumerate(["AAA", "BBB", "CCC", "DDD"], start=1):
            rows.append(
                {
                    "season": 2019, "round": round_number, "driver": driver,
                    "grid": float(position), "finish": float(position),
                    "points": 0.0, "status": "Finished", "laps": 50.0,
                    "classified_position": str(position), "classified": True,
                }
            )
    return pd.DataFrame(rows)


def test_predictor_never_sees_outcomes_or_future_races():
    calls = []

    def spy(race, history):
        calls.append((race.copy(), history.copy()))
        return race["grid"]

    metrics.backtest(_table(), spy, first_season=2019)

    assert len(calls) == 3
    for race, history in calls:
        assert not set(metrics.LEAKY_COLUMNS) & set(race.columns)
        round_number = int(race["round"].iloc[0])
        assert (history["round"] < round_number).all()


def test_perfect_predictor_scores_perfectly():
    result = metrics.backtest(_table(), lambda race, history: race["grid"], first_season=2019)
    assert (result["mae"] == 0).all()
    assert (result["spearman"] == 1).all()


def test_grid_baseline_puts_pit_lane_starts_last():
    race = pd.DataFrame({"grid": [1.0, 0.0, 2.0]})
    score = baselines.grid_baseline(race, pd.DataFrame())
    assert score.rank(method="first").tolist() == [1.0, 3.0, 2.0]

def test_constructor_form_ranks_the_stronger_team_first():
    history = pd.DataFrame(
        {
            "season": [2019, 2019, 2019, 2019],
            "round": [1, 1, 2, 2],
            "team_id": ["fast", "slow", "fast", "slow"],
            "finish": [1.0, 10.0, 2.0, 12.0],
        }
    )
    race = pd.DataFrame({"team_id": ["slow", "fast"], "grid": [1.0, 2.0]})

    score = baselines.constructor_form_baseline(race, history)

    # "fast" starts behind on the grid but should still be ranked first
    assert score.rank(method="first").tolist() == [2.0, 1.0]


def test_constructor_form_falls_back_to_grid_without_history():
    race = pd.DataFrame({"team_id": ["a", "b"], "grid": [2.0, 1.0]})
    score = baselines.constructor_form_baseline(race, pd.DataFrame())
    assert score.rank(method="first").tolist() == [2.0, 1.0]