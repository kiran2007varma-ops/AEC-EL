"""Streamlit pitch forecast and held-out evaluation."""

from collections import Counter
from datetime import date, timedelta
import json

import joblib
import pandas as pd
import streamlit as st

from cricket_data import ARCHIVES, WEATHER
from match_strategy import STRATEGY_MODEL, strategy_snapshot
from predict import DEFAULT_MODEL, forecast


st.set_page_config(page_title="Cricket Pitch Forecast", page_icon="🏏", layout="wide")
st.title("Cricket pitch forecast")
st.caption("Pre-toss forecasts for the IPL and men’s T20 internationals")


@st.cache_resource
def load_model():
    return joblib.load(DEFAULT_MODEL)


@st.cache_resource
def load_strategy_model():
    return joblib.load(STRATEGY_MODEL)


def show_strategy(snapshot, competition, evidence):
    st.subheader("Pitch profile")
    st.caption("First-innings estimates by phase. Values in parentheses show the difference from the recent competition average.")
    columns = {"scoring": "Runs per over", "pace": "Pace wickets / 100 balls",
               "spin": "Spin wickets / 100 balls"}
    st.dataframe(pd.DataFrame([
        {"Phase": phase["phase"], **{
            title: f"{phase[key]:.1f} ({phase[key] - phase[f'typical_{key}']:+.1f})"
            for key, title in columns.items()
        }} for phase in snapshot["profile"]
    ]), hide_index=True)
    with st.expander("Delivery counts behind the venue history"):
        st.dataframe(pd.DataFrame([
            {"Phase": phase["phase"], "Legal balls": phase["scoring_balls"],
             "Pace balls": phase["pace_balls"], "Spin balls": phase["spin_balls"]}
            for phase in snapshot["profile"]
        ]), hide_index=True)

    toss = snapshot["toss"]
    st.subheader("Matchup toss simulator")
    st.caption(f"Estimated chance of {toss['team']} beating {toss['opponent']} if {toss['team']} wins the toss.")
    bat, field = st.columns(2)
    for column, action, title in ((bat, "bat", "Bat first"), (field, "field", "Field first")):
        column.metric(title, f"{toss['probabilities'][action]:.1%}")
        column.caption(f"Venue sample · {toss['venue_counts'][action]} times the toss winner chose this option")
    form_counts = " · ".join(f"{team} {count}" for team, count in toss["team_counts"].items())
    st.caption(f"Recent decisive matches used for team form · {form_counts}")
    low, high = toss["edge_range"]
    st.caption(f"Bat-first edge · {100 * toss['edge']:+.1f} percentage points. "
               f"90% model-fit range {100 * low:+.1f} to {100 * high:+.1f} points. "
               "Estimates use historical choices and can reflect differences in who chose to bat or field.")
    actions = {"bat": "bat first", "field": "field first"}
    weaker = [actions[row["action"]] for row in evidence.get("toss", [])
              if row["competition"] == competition and row["model_brier"] >= row["venue_brier"]]
    if weaker:
        st.caption(f"The venue baseline matched or beat the model for {' and '.join(weaker)} "
                   f"in later {competition} matches.")


if not DEFAULT_MODEL.exists():
    st.error("Run train.py to create the pitch model before opening the app.")
    st.stop()

model = load_model()
strategy_report = STRATEGY_MODEL.with_name("strategy_evaluation.json")
strategy_evidence = (json.loads(strategy_report.read_text(encoding="utf-8")) if strategy_report.exists() else {})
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
    strategy_ready = STRATEGY_MODEL.exists()
    captain = (st.selectbox("Assume this team wins the toss", list(dict.fromkeys((team_a, team_b))))
               if strategy_ready else team_a)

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
                snapshot = (strategy_snapshot(load_strategy_model(), day.isoformat(), competition, venue,
                                              [team_a, team_b], captain) if strategy_ready else None)
        except ValueError as error:
            st.error(str(error))
        else:
            first, second, third = st.columns([1.15, 1, 1.3])
            first.metric("Most likely pitch category", result["pitch"])
            second.metric("First-innings runs", result["first_innings_runs"])
            low, high = result["score_range"]
            second.caption(f"Estimated score range · {low}–{high} runs")
            strategy = result["strategy"]
            if snapshot:
                third.metric("Toss suggestion", snapshot["toss"]["suggestion"])
                third.caption(f"If {captain} wins the toss")
            elif strategy["matches"]:
                third.metric("Historical toss suggestion", strategy["suggestion"])
                scope = " with this pitch label" if strategy["same_pitch_category"] else ""
                third.caption(f"Batting first won {strategy['bat_first_wins']} of {strategy['matches']} "
                              f"decisive recent matches{scope} at this venue in this competition.")
            else:
                third.metric("Historical toss suggestion", strategy["suggestion"])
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
            st.caption("Pitch categories are inferred from match outcomes and bowling styles.")
            if snapshot:
                show_strategy(snapshot, competition, strategy_evidence)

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

    if strategy_evidence:
        with st.expander("Pitch profile and toss simulator evaluation"):
            st.caption(f"Later matches from {strategy_evidence['test_from']} through {strategy_evidence['test_through']}. "
                       "Lower error and Brier scores are better.")
            profiles = pd.DataFrame(strategy_evidence["profile"])
            st.dataframe(profiles.loc[profiles["competition"].eq(competition),
                                      ["phase", "metric", "innings", "model_mae", "venue_mae"]]
                         .rename(columns={"phase": "Phase", "metric": "Metric", "innings": "Innings",
                                          "model_mae": "Model MAE", "venue_mae": "Venue MAE"}).round(3),
                         hide_index=True)
            scenarios = pd.DataFrame(strategy_evidence["toss"])
            st.dataframe(scenarios.loc[scenarios["competition"].eq(competition),
                                       ["action", "matches", "model_brier", "venue_brier"]]
                         .rename(columns={"action": "Toss choice", "matches": "Matches",
                                          "model_brier": "Model Brier", "venue_brier": "Venue Brier"}).round(3),
                         hide_index=True)
            st.caption("Only the chosen action has an observed match result in the evaluation.")
