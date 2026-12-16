"""Train, compare and save pre-toss models using a chronological holdout."""

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.special import softmax
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import (accuracy_score, classification_report, confusion_matrix, f1_score,
                             log_loss, mean_absolute_error, root_mean_squared_error)
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.utils.class_weight import compute_sample_weight
from xgboost import XGBClassifier, XGBRegressor

from cricket_data import ARCHIVES, CLASSES, WEATHER, load_styles, make_features, read_matches, venue_key


PRIOR_COLUMNS = ["venue_prior_batting", "venue_prior_balanced", "venue_prior_pace", "venue_prior_spin"]
CLASS_IDS = list(range(len(CLASSES)))
SEED = 42
WORKERS = min(6, os.cpu_count() or 1)


def join_weather(matches, path):
    weather = pd.read_csv(path, dtype={"date": str})
    weather["ground"] = weather["venue"].map(venue_key)
    weather["date"] = (pd.to_datetime(weather["date"], format="%Y-%m-%d") +
                       pd.Timedelta(days=1)).dt.strftime("%Y-%m-%d")
    columns = ["ground", "date", *WEATHER]
    for column in WEATHER:
        weather[column] = pd.to_numeric(weather[column], errors="raise")
    return matches.merge(weather[columns], on=["ground", "date"], how="left", validate="many_to_one")


def chronological_splits(data):
    dates = data["date"].to_numpy()
    cuts = [dates[int(len(dates) * fraction)] for fraction in (0.60, 0.73, 0.82)]
    train_end, validation_end, calibration_end = cuts
    return [
        data[dates < train_end],
        data[(dates >= train_end) & (dates < validation_end)],
        data[(dates >= validation_end) & (dates < calibration_end)],
        data[dates >= calibration_end],
    ]


def candidates(task):
    if task == "classification":
        for c in (0.1, 1.0, 10.0):
            yield "Logistic regression", make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True), StandardScaler(),
                LogisticRegression(alpha=1 / c, class_weight="balanced", max_iter=1500))
        forest, boosted = RandomForestClassifier, XGBClassifier
    else:
        for alpha in (1.0, 10.0, 100.0):
            yield "Ridge", make_pipeline(
                SimpleImputer(strategy="median", add_indicator=True), StandardScaler(), Ridge(alpha=alpha))
        forest, boosted = RandomForestRegressor, XGBRegressor

    for depth, leaf in ((5, 12), (9, 12), (12, 20)):
        options = {"class_weight": "balanced_subsample"} if task == "classification" else {}
        yield "Random forest", forest(n_estimators=220, max_depth=depth, min_samples_leaf=leaf,
                                      max_features=0.75, n_jobs=WORKERS, random_state=SEED, **options)
    for depth, trees in ((2, 180), (3, 220), (4, 150)):
        options = {"objective": "multi:softprob", "num_class": len(CLASSES)} if task == "classification" else {}
        yield "XGBoost", boosted(max_depth=depth, n_estimators=trees, learning_rate=0.035,
                                 min_child_weight=8, subsample=0.85, colsample_bytree=0.85,
                                 tree_method="hist", n_jobs=WORKERS, random_state=SEED, **options)


def fit_candidate(name, model, rows, columns, target):
    options = {}
    if target == "class_id" and name.startswith("XGBoost"):
        options["sample_weight"] = compute_sample_weight("balanced", rows[target])
    model.fit(rows[columns], rows[target], **options)


def tune(task, train, validation, core_features, weather_enabled):
    classification = task == "classification"
    target = "class_id" if classification else "runs"
    results = {}
    sets = [core_features, core_features + list(WEATHER)] if weather_enabled else [core_features]
    for columns in sets:
        use_weather = len(columns) > len(core_features)
        for name, model in candidates(task):
            fit_candidate(name, model, train, columns, target)
            predictions = model.predict(validation[columns])
            if classification:
                score = f1_score(validation[target], predictions, labels=CLASS_IDS,
                                 average="macro", zero_division=0)
            else:
                score = -mean_absolute_error(validation[target], predictions)
            key = name + (" + weather" if use_weather else "")
            if key not in results or score > results[key]["validation_score"]:
                results[key] = {"model": model, "columns": columns, "validation_score": float(score)}
    return results


def with_temperature(probabilities, temperature):
    return softmax(np.log(np.clip(probabilities, 1e-9, 1)) / temperature, axis=1)


def calibrated_probabilities(model, frame, calibration):
    raw = model.predict_proba(frame)
    if isinstance(calibration, (int, float)):
        return with_temperature(raw, calibration)
    return apply_calibration(raw, frame[PRIOR_COLUMNS].to_numpy(), calibration)


def apply_calibration(raw, venue_prior, calibration):
    temperature, prior_strength, venue_weight, class_prior = calibration
    logits = np.log(np.clip(raw, 1e-9, 1)) / temperature + prior_strength * np.log(class_prior)
    return (1 - venue_weight) * softmax(logits, axis=1) + venue_weight * venue_prior


def fit_class_calibration(raw, venue_prior, labels, class_prior):
    # Class weighting helps model selection on rare pitch types. Restore the
    # empirical class frequencies and test shrinkage toward the venue prior.
    candidates = [(t, strength, weight, class_prior)
                  for t in (0.8, 1.0, 1.25, 1.6, 2.0)
                  for strength in (0.0, 0.35, 0.7, 1.0)
                  for weight in (0.0, 0.25, 0.50, 0.75)]
    return min(candidates, key=lambda spec: log_loss(
        labels, apply_calibration(raw, venue_prior, spec), labels=CLASS_IDS))


def classification_metrics(actual, probabilities):
    predictions = probabilities.argmax(axis=1)
    return {
        "accuracy": accuracy_score(actual, predictions),
        "macro_f1": f1_score(actual, predictions, average="macro", labels=CLASS_IDS, zero_division=0),
        "log_loss": log_loss(actual, probabilities, labels=CLASS_IDS),
        "per_class": classification_report(actual, predictions, labels=CLASS_IDS,
                                           target_names=CLASSES, output_dict=True, zero_division=0),
        "confusion_matrix": confusion_matrix(actual, predictions, labels=CLASS_IDS).tolist(),
    }


def regression_metrics(actual, predicted):
    return {"mae": mean_absolute_error(actual, predicted), "rmse": root_mean_squared_error(actual, predicted)}


def winner(results):
    return max(results, key=lambda name: results[name]["validation_score"])


def file_hash(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--styles", type=Path, help="Optional CSV with identifier,bowling_type")
    parser.add_argument("--weather", type=Path, help="Optional observed daily weather CSV, joined at a one-day lag")
    parser.add_argument("--threshold", type=float, default=0.55)
    args = parser.parse_args()
    if not math.isfinite(args.threshold) or args.threshold <= 0:
        parser.error("--threshold must be positive and finite")

    matches = read_matches(args.data, load_styles(args.data, args.styles))
    print(f"Loaded {len(matches)} eligible matches. Building strictly prior features.", flush=True)
    data = make_features(matches, args.threshold)
    history_fields = list(matches.columns) + ["label"]
    feature_columns = [col for col in data if col not in history_fields]
    if args.weather:
        data = join_weather(data, args.weather)
        coverage = data[WEATHER[0]].notna().sum()
        if not coverage:
            raise ValueError("No weather rows matched the ground and previous day.")
    splits = chronological_splits(data)
    if any(split.empty for split in splits):
        raise ValueError("Each chronological split needs matches on distinct dates.")
    classified = [split[split["label"].notna()].assign(
        class_id=lambda frame: frame["label"].map(CLASSES.index)) for split in splits]
    train, validation, calibration, test = classified
    if set(train["class_id"]) != set(CLASS_IDS) or calibration.empty:
        raise ValueError("Training requires examples of all four pitch classes and labeled calibration matches.")

    print("Tuning classification and regression models on validation dates.", flush=True)
    classifiers = tune("classification", train, validation, feature_columns, bool(args.weather))
    regressors = tune("regression", *splits[:2], feature_columns, bool(args.weather))
    classifier_name, regressor_name = winner(classifiers), winner(regressors)
    dry_classifier_name = winner({k: v for k, v in classifiers.items() if not k.endswith(" + weather")})
    dry_regressor_name = winner({k: v for k, v in regressors.items() if not k.endswith(" + weather")})
    classifier, regressor = classifiers[classifier_name], regressors[regressor_name]
    fit_class = pd.concat([train, validation], ignore_index=True)
    fit_score = pd.concat(splits[:2], ignore_index=True)
    for pool, rows, target in ((classifiers, fit_class, "class_id"), (regressors, fit_score, "runs")):
        for name, candidate in pool.items():
            fit_candidate(name, candidate["model"], rows, candidate["columns"], target)

    score_test = splits[-1]
    majority = (np.bincount(train["class_id"], minlength=len(CLASSES)) + 1) / (len(train) + len(CLASSES))
    fit_prior = (np.bincount(fit_class["class_id"], minlength=len(CLASSES)) + 1) / (
        len(fit_class) + len(CLASSES))
    report = {
        "label_threshold": args.threshold, "pitch_class_order": CLASSES,
        "split_periods": {
            name: {"from": x["date"].min(), "through": x["date"].max(), "matches": len(x),
                   "labeled_matches": len(y),
                   "weather_matches": int(x[WEATHER[0]].notna().sum()) if args.weather else 0}
            for name, x, y in zip(("train", "validation", "calibration", "test"), splits, classified)
        },
        "coverage": {
            name: {"matches": len(group), "labeled": int(group["label"].notna().sum()),
                   "typed_ball_share": float((group["pace_balls"] + group["spin_balls"]).sum() / group["legal"].sum()),
                   "weather_matches": int(group[WEATHER[0]].notna().sum()) if args.weather else 0}
            for name, group in data.groupby("competition")
        },
        "classification": {
            "champion": classifier_name, "without_weather": dry_classifier_name, "test": {
                "Majority class": classification_metrics(test["class_id"], np.tile(majority, (len(test), 1))),
                "Venue prior": classification_metrics(test["class_id"], test[PRIOR_COLUMNS].to_numpy()),
            }
        },
        "regression": {
            "champion": regressor_name, "without_weather": dry_regressor_name,
            "test": {"Venue average": regression_metrics(score_test["runs"], score_test["venue_runs"])},
        },
        "sources_sha256": {
            path.name: file_hash(path)
            for path in [*(args.data / filename for filename in ARCHIVES.values()),
                         args.styles or args.data / "player_meta.csv", *([args.weather] if args.weather else [])]
        },
    }
    for name, candidate in classifiers.items():
        candidate["name"] = name
        model, columns = candidate["model"], candidate["columns"]
        raw = model.predict_proba(calibration[columns])
        spec = fit_class_calibration(raw, calibration[PRIOR_COLUMNS].to_numpy(), calibration["class_id"], fit_prior)
        candidate["calibration"] = spec
        predictions = calibrated_probabilities(model, test[columns], spec)
        report["classification"]["test"][name] = classification_metrics(test["class_id"], predictions) | {
            "validation_macro_f1": candidate["validation_score"], "temperature": spec[0],
            "class_prior_strength": spec[1], "venue_prior_weight": spec[2]}
    for name, candidate in regressors.items():
        candidate["name"] = name
        predictions = candidate["model"].predict(score_test[candidate["columns"]])
        report["regression"]["test"][name] = regression_metrics(score_test["runs"], predictions) | {
            "validation_mae": -candidate["validation_score"]}

    score_calibration = splits[2]
    dry_classifier = classifiers[dry_classifier_name]
    dry_regressor = regressors[dry_regressor_name]
    for candidate in (regressor, dry_regressor):
        fitted = candidate["model"].predict(score_calibration[candidate["columns"]])
        errors = np.abs(score_calibration["runs"] - fitted)
        rank = min(len(errors) - 1, math.ceil((len(errors) + 1) * 0.80) - 1)
        candidate["interval_radius"] = float(np.sort(errors)[rank])
    interval_radius = regressor["interval_radius"]
    scores = regressor["model"].predict(score_test[regressor["columns"]])
    probabilities = calibrated_probabilities(classifier["model"], test[classifier["columns"]],
                                             classifier["calibration"])
    report["regression"]["interval"] = {
        "target_coverage": 0.80, "radius_runs": interval_radius,
        "test_coverage": float(np.mean(np.abs(score_test["runs"] - scores) <= interval_radius)),
    }
    report["by_competition"] = {}
    for name in ARCHIVES:
        labels_here = test["competition"].eq(name)
        scores_here = score_test["competition"].eq(name)
        report["by_competition"][name] = {
            "classifier": classification_metrics(test.loc[labels_here, "class_id"], probabilities[labels_here])
            if labels_here.any() else None,
            "regressor": regression_metrics(score_test.loc[scores_here, "runs"], scores[scores_here])
            if scores_here.any() else None,
        }

    args.output.mkdir(parents=True, exist_ok=True)
    background = fit_class[classifier["columns"]].sample(n=min(16, len(fit_class)), random_state=SEED)
    joblib.dump({
        "classifier": classifier, "regressor": regressor,
        "dry_classifier": dry_classifier, "dry_regressor": dry_regressor,
        "history": data[history_fields].to_dict("records"), "background": background,
        "calibration_through": splits[2]["date"].max(),
        "last_match": data["date"].max(),
    }, args.output / "pitch_model.joblib", compress=3)
    test[["match_id", "date", "competition", "label"]].assign(
        prediction=np.array(CLASSES)[probabilities.argmax(axis=1)],
        **{label: probabilities[:, i] for i, label in enumerate(CLASSES)},
    ).to_csv(args.output / "pitch_predictions.csv", index=False)
    score_test[["match_id", "date", "competition", "runs"]].assign(
        prediction=scores).to_csv(args.output / "score_predictions.csv", index=False)
    (args.output / "evaluation.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({
        "classification": {k: round(v["macro_f1"], 3) for k, v in report["classification"]["test"].items()},
        "regression": {k: round(v["mae"], 2) for k, v in report["regression"]["test"].items()},
        "selected": [classifier_name, regressor_name],
    }, indent=2))


if __name__ == "__main__":
    main()
