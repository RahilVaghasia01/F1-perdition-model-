import pandas as pd


def grid_baseline(race: pd.DataFrame, history: pd.DataFrame) -> pd.Series:
    """Finish where you start. Pit-lane starts (grid 0) go to the back."""
    grid = race["grid"]
    return grid.where(grid > 0, grid.max() + 1)

def constructor_form_baseline(
    race: pd.DataFrame, history: pd.DataFrame, n_races: int = 5
) -> pd.Series:
    """Rank by the team's mean finish over the last n races, grid breaks ties."""
    grid_score = grid_baseline(race, history)
    if history.empty:
        return grid_score

    recent_races = history[["season", "round"]].drop_duplicates().tail(n_races)
    recent = history.merge(recent_races, on=["season", "round"])
    team_form = recent.groupby("team_id")["finish"].mean()

    score = race["team_id"].map(team_form)
    score = score.fillna(score.max() + 1 if score.notna().any() else 0)
    return score + grid_score / 100