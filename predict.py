"""Forecast pitch class and first-innings score before the toss."""

import argparse
from datetime import date
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import beta

from cricket_data import ALIASES, ARCHIVES, CLASSES, WEATHER, match_features, venue_key
from train import calibrated_probabilities


DEFAULT_MODEL = Path(__file__).resolve().parent / "artifacts" / "pitch_model.joblib"


def toss_card(venue_matches, pitch):
    decisive = [row for row in venue_matches if np.isfinite(row["bat_won"])]
    similar = [row for row in decisive if row["label"] == pitch]
    used_similar = len(similar) >= 10
    outcomes = [row["bat_won"] for row in (similar if used_similar else decisive)]
    wins, total = sum(outcomes), len(outcomes)
    bat_support = beta.sf(0.5, 1 + wins, 1 + total - wins)
    direction = "Bat first" if bat_support >= 0.5 else "Field first"
    support = max(bat_support, 1 - bat_support)
    if total < 5:
        choice = "Too few venue matches"
    elif total >= 10 and support > 0.95:
        choice = direction
    elif support >= 0.60:
        choice = f"Lean {direction.lower()}"
    else:
        choice = "Little venue edge"
    return {
        "suggestion": choice, "matches": total, "bat_first_wins": int(wins),
        "bat_first_win_share": wins / total if total else None,
        "same_pitch_category": used_similar,
    }


def forecast(bundle, day, competition, venue, teams, weather=None, explain=False):
    day = date.fromisoformat(day).isoformat()
    if day <= bundle["calibration_through"]:
        raise ValueError(f"Choose a date after the calibration period ended on {bundle['calibration_through']}.")
    if competition not in ARCHIVES:
        raise ValueError("Choose IPL or T20I.")
    ground = venue_key(venue)
    teams = [ALIASES.get(team.strip(), team.strip()) for team in teams]
    if len(teams) != 2 or not all(teams) or teams[0] == teams[1] or not ground:
        raise ValueError("Enter a venue and two different team names.")

    history, features = match_features(bundle["history"], day, competition, ground, *teams)
    weather_used = weather is not None and all(np.isfinite(weather.get(key, np.nan)) for key in WEATHER)
    classifier = bundle["classifier"] if weather_used else bundle["dry_classifier"]
    regressor = bundle["regressor"] if weather_used else bundle["dry_regressor"]
    if weather_used:
        features.update(weather)
    row = pd.DataFrame([features])
    calibration = classifier.get("calibration", classifier.get("temperature"))
    probabilities = calibrated_probabilities(classifier["model"], row[classifier["columns"]], calibration)[0]
    top_class = int(probabilities.argmax())
    score = float(regressor["model"].predict(row[regressor["columns"]])[0])
    radius = regressor["interval_radius"]
    result = {
        "pitch": CLASSES[top_class], "probabilities": dict(zip(CLASSES, probabilities.tolist())),
        "first_innings_runs": round(score), "score_range": [max(0, round(score - radius)), round(score + radius)],
        "venue_recent_matches": features["venue_matches"], "venue_average": round(features["venue_runs"]),
        "strategy": toss_card(history.venue[competition, ground], CLASSES[top_class]),
        "models": {"pitch": classifier["name"], "score": regressor["name"]},
    }
    if explain:
        import shap

        columns = classifier["columns"]

        def probability(data):
            frame = pd.DataFrame(data, columns=columns)
            return calibrated_probabilities(classifier["model"], frame, calibration)[:, top_class]

        explainer = shap.Explainer(probability, bundle["background"][columns], algorithm="permutation", seed=42)
        values = explainer(row[columns], max_evals=4 * len(columns) + 2, silent=True).values[0]
        drivers = np.argsort(np.abs(values))[::-1][:5]
        result["shap_drivers"] = {columns[i]: float(values[i]) for i in drivers}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    parser.add_argument("--date", required=True)
    parser.add_argument("--competition", choices=ARCHIVES, required=True)
    parser.add_argument("--venue", required=True)
    parser.add_argument("--teams", nargs=2, required=True)
    parser.add_argument("--weather", type=float, nargs=5, metavar=("TEMP", "HUMIDITY", "WIND", "CLOUD", "RAIN"),
                        help="Previous local day's observed mean C, mean %RH, mean km/h, mean cloud %, total mm")
    parser.add_argument("--explain", action="store_true")
    args = parser.parse_args()
    if not args.model.exists():
        parser.error(f"Model file missing: {args.model}. Run train.py first.")
    try:
        result = forecast(joblib.load(args.model), args.date, args.competition, args.venue, args.teams,
                          dict(zip(WEATHER, args.weather)) if args.weather else None, args.explain)
    except ValueError as error:
        parser.error(str(error))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
