"""Streamlit pitch forecast and held-out evaluation."""

from collections import Counter
from datetime import date, timedelta
import json

import joblib
import pandas as pd
import streamlit as st

from cricket_data import ARCHIVES, WEATHER
from predict import DEFAULT_MODEL, forecast


st.set_page_config(page_title="Cricket Pitch Forecast", page_icon="🏏", layout="wide")
st.title("Cricket pitch forecast")
st.caption("Pre-toss forecasts for the IPL and men’s T20 internationals")


@st.cache_resource
def load_model():
    return joblib.load(DEFAULT_MODEL)


if not DEFAULT_MODEL.exists():
    st.error("Run train.py to create the pitch model before opening the app.")
    st.stop()

model = load_model()
predict_tab, evaluation_tab = st.tabs(["Forecast", "Model evaluation"])

with predict_tab:
    competition = st.selectbox("Competition", list(ARCHIVES))
    matches = [row for row in model["history"] if row["competition"] == competition]
    known_venues = {row["ground"]: row["venue"] for row in matches}
    venue_options = sorted(known_venues.values())
    most_played_ground = Counter(row["ground"] for row in matches).most_common(1)[0][0]
    default_venue = known_venues[most_played_ground]
    team_options = sorted({row[side] for row in matches for side in ("batting", "bowling")})
    min_day = date.fromisoformat(model["calibration_through"]) + timedelta(days=1)
    default_day = date.fromisoformat(model["last_match"]) + timedelta(days=1)
    ground_col, date_col = st.columns([2, 1])
    venue = ground_col.selectbox("Venue", venue_options, index=venue_options.index(default_venue))
    day = date_col.date_input("Match date", default_day, min_value=min_day, max_value=default_day + timedelta(days=3650))
    team_a_col, team_b_col = st.columns(2)
    team_a = team_a_col.selectbox("Team A", team_options, index=len(team_options) - 1)
    team_b = team_b_col.selectbox("Team B", team_options, index=len(team_options) - 2)

    weather_models = any(name.endswith(" + weather") for name in (
        model["classifier"]["name"], model["regressor"]["name"]))
    use_weather = weather_models and st.checkbox("Use the previous day’s observed weather")
    with st.form("forecast"):
        weather = None
        if use_weather:
            st.caption("Use daily means for temperature, humidity, wind and cloud cover, and the daily rainfall total.")
            fields = st.columns(5)
            values = [
                fields[0].number_input("Temperature (°C)", -60.0, 65.0, 25.0),
                fields[1].number_input("Humidity (%)", 0.0, 100.0, 65.0),
                fields[2].number_input("Wind (km/h)", 0.0, 250.0, 12.0),
                fields[3].number_input("Cloud cover (%)", 0.0, 100.0, 40.0),
                fields[4].number_input("Rainfall (mm)", 0.0, 1000.0, 0.0),
            ]
            weather = dict(zip(WEATHER, values))
        explain = st.checkbox("Show SHAP drivers", value=True)
        submitted = st.form_submit_button("Forecast pitch", type="primary")

    if submitted:
        try:
            with st.spinner("Computing the forecast"):
                result = forecast(model, day.isoformat(), competition, venue, [team_a, team_b], weather, explain)
        except ValueError as error:
            st.error(str(error))
        else:
            first, second, third = st.columns([1.15, 1, 1.3])
            first.metric("Most likely pitch category", result["pitch"])
            second.metric("First-innings runs", result["first_innings_runs"])
            low, high = result["score_range"]
            second.caption(f"Estimated score range · {low}–{high} runs")
            strategy = result["strategy"]
            third.metric("Toss suggestion", strategy["suggestion"])
            if strategy["matches"]:
                scope = " with this pitch label" if strategy["same_pitch_category"] else ""
                third.caption(f"Batting first won {strategy['bat_first_wins']} of {strategy['matches']} "
                              f"decisive recent matches{scope} at this venue in this competition.")
            else:
                third.caption("No decisive earlier matches at this venue in this competition.")
            st.caption(f"Venue history used · {result['venue_recent_matches']} eligible matches before {day:%d %b %Y}")

            probability_col, explanation_col = st.columns(2)
            with probability_col:
                st.subheader("Pitch probabilities")
                for label, probability in result["probabilities"].items():
                    st.progress(probability, text=f"{label} · {probability:.1%}")
            with explanation_col:
                if explain:
                    st.subheader(f"Drivers for {result['pitch'].lower()}")
                    st.dataframe(pd.DataFrame([
                        {"Feature": name.replace("_", " ").capitalize(), "Impact (pp)": round(100 * value, 2)}
                        for name, value in result["shap_drivers"].items()
                    ]), hide_index=True)
            st.caption("Pitch categories are inferred from match outcomes and bowling styles. "
                       "Toss guidance uses historical venue results.")

with evaluation_tab:
    report = json.loads(DEFAULT_MODEL.with_name("evaluation.json").read_text(encoding="utf-8"))
    test = report["split_periods"]["test"]
    st.caption(f"Held-out matches from {test['from']} through {test['through']} · "
               f"{test['matches']} scoring targets and {test['labeled_matches']} pitch labels")
    classification, regression = st.columns(2)
    with classification:
        st.subheader("Pitch classification")
        st.caption(f"Validation selection · {report['classification']['champion']}")
        st.dataframe(pd.DataFrame([
            {"Model": name, "Macro-F1": round(result["macro_f1"], 3), "Accuracy": round(result["accuracy"], 3)}
            for name, result in report["classification"]["test"].items()
        ]), hide_index=True)
    with regression:
        st.subheader("First-innings score")
        st.caption(f"Validation selection · {report['regression']['champion']}")
        st.dataframe(pd.DataFrame([
            {"Model": name, "MAE (runs)": round(result["mae"], 2), "RMSE (runs)": round(result["rmse"], 2)}
            for name, result in report["regression"]["test"].items()
        ]), hide_index=True)
        interval = report["regression"]["interval"]
        st.caption(f"The 80% score range covered {interval['test_coverage']:.1%} of held-out scores.")
    with st.expander("Pitch results by category"):
        champion = report["classification"]["test"][report["classification"]["champion"]]
        classes = report["pitch_class_order"]
        st.dataframe(pd.DataFrame([
            {"Pitch": label, "Precision": round(champion["per_class"][label]["precision"], 3),
             "Recall": round(champion["per_class"][label]["recall"], 3),
             "F1": round(champion["per_class"][label]["f1-score"], 3),
             "Holdout matches": champion["per_class"][label]["support"]}
            for label in classes
        ]), hide_index=True)
        st.caption("Confusion matrix · rows are observed proxy labels and columns are predictions")
        st.dataframe(pd.DataFrame(champion["confusion_matrix"], index=classes, columns=classes))
