from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st

DATA = Path(__file__).resolve().parents[1] / "app_data" / "predictions.parquet"
BINS = [0, 0.02, 0.05, 0.1, 0.2, 0.35, 0.5, 0.75, 1.0]

st.set_page_config(page_title="Apex", page_icon="🏎️", layout="wide")


@st.cache_data
def load() -> pd.DataFrame:
    return pd.read_parquet(DATA)


def calibration(df: pd.DataFrame) -> pd.DataFrame:
    return (
        df.groupby(pd.cut(df["p_podium"], BINS), observed=True)
        .agg(predicted=("p_podium", "mean"), observed=("podium", "mean"), n=("podium", "size"))
        .reset_index(drop=True)
    )


df = load()
st.title("Apex: F1 race outcome predictions")
st.caption(
    "Every prediction is out-of-sample: each season is predicted by a model "
    "trained only on earlier seasons."
)

races = df[["season", "round", "event"]].drop_duplicates().sort_values(["season", "round"])
season = st.sidebar.selectbox("Season", sorted(races["season"].unique(), reverse=True))
season_races = races[races["season"] == season]
names = dict(zip(season_races["round"], season_races["event"]))
round_number = st.sidebar.selectbox(
    "Race", list(names), format_func=lambda r: f"R{r}: {names[r]}"
)
race = df[(df["season"] == season) & (df["round"] == round_number)]
race = race.sort_values("predicted_position")

race_tab, calibration_tab = st.tabs(["Race", "Model calibration"])

with race_tab:
    st.subheader(f"{season} {names[round_number]}")
    left, right = st.columns(2)

    chart = px.bar(
        race.sort_values("p_podium"),
        x="p_podium",
        y="driver",
        orientation="h",
        labels={"p_podium": "Podium probability", "driver": ""},
    )
    chart.update_xaxes(tickformat=".0%")
    left.plotly_chart(chart)

    table = pd.DataFrame(
        {
            "Predicted": race["predicted_position"],
            "Driver": race["driver"],
            "Team": race["team_id"],
            "Grid": race["grid_clean"].astype(int),
            "Podium %": (race["p_podium"] * 100).round(1),
            "Actual": race["finish"],
        }
    )
    right.dataframe(table, hide_index=True)

with calibration_tab:
    scored = df.dropna(subset=["finish"]).assign(podium=lambda d: (d["finish"] <= 3).astype(int))
    brier = ((scored["p_podium"] - scored["podium"]) ** 2).mean()
    st.metric("Podium Brier score (all out-of-sample races)", f"{brier:.4f}")

    fig = px.scatter(
        calibration(scored),
        x="predicted",
        y="observed",
        size="n",
        labels={"predicted": "Predicted podium probability", "observed": "Observed frequency"},
    )
    fig.add_shape(type="line", x0=0, y0=0, x1=1, y1=1, line={"dash": "dash"})
    st.plotly_chart(fig)
    st.caption("Points on the dashed line mean the stated probability matches how often it happened.")