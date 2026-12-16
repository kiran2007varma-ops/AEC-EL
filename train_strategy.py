"""Fit and evaluate the pitch profile and toss simulator on chronological data."""

import argparse
from datetime import date
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression, Ridge
from sklearn.metrics import brier_score_loss, log_loss, mean_absolute_error
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from threadpoolctl import threadpool_limits

from cricket_data import ARCHIVES, PHASES, load_styles, read_matches
from match_strategy import ACTIONS, PROFILE_METRICS, StrategyHistory, feature_rows, profile_rate


def training_rows(matches):
    history = StrategyHistory()
    profile_rows, toss_rows = [], []
    for day, group in matches.groupby("date", sort=True):
        batch = group.to_dict("records")
        for row in batch:
            competition = row["competition"]
            captain = row["toss_team"]
            teams = (row["bowling"], row["batting"]) if captain == row["bowling"] else (
                row["batting"], row["bowling"])
            profile, toss, _, priors = feature_rows(history, day, competition, row["ground"], teams)
            metadata = {"date": day, "competition": competition}
            for name, features, observed in zip(PHASES, profile, row["phases"]):
                if observed["legal"]:
                    profile_rows.append(features | metadata | {
                        "phase": name,
                        **{f"actual_{key}": value for key, value in observed.items()},
                    })
            if np.isfinite(row["toss_won_match"]):
                action = row["toss_action"]
                toss_rows.append(toss | metadata | {
                    "action": action, "win": int(row["toss_won_match"]), "prior": priors[action],
                })
        for row in batch:
            history.update(row)
    return pd.DataFrame(profile_rows), pd.DataFrame(toss_rows)


def fit_win_model(rows, columns):
    model = make_pipeline(StandardScaler(), LogisticRegression(alpha=25, max_iter=500))
    return model.fit(rows[columns], rows["win"])


def fit_models(profile, toss, cutoff, bootstrap_count):
    profile_columns = [col for col in profile if col not in ("date", "competition", "phase")
                       and not col.startswith("actual_")]
    toss_columns = [col for col in toss if col not in ("date", "competition", "action", "win", "prior")]
    models = {"profile_features": profile_columns, "toss_features": toss_columns,
              "profile_models": {}, "toss_models": {}, "toss_bootstrap": {}}
    for metric, (event, balls, scale, _) in PROFILE_METRICS.items():
        rows = profile[(profile["date"] < cutoff) & (profile[f"actual_{balls}"] > 0)]
        deliveries = rows[f"actual_{balls}"]
        residual = scale * rows[f"actual_{event}"] / deliveries - rows[f"venue_{metric}"]
        model = make_pipeline(StandardScaler(), Ridge(alpha=120))
        model.fit(rows[profile_columns], residual, ridge__sample_weight=deliveries / 18)
        models["profile_models"][metric] = model

    rng = np.random.default_rng(42)
    for action in ACTIONS:
        rows = toss[(toss["date"] < cutoff) & toss["action"].eq(action)]
        if rows["win"].nunique() != 2:
            raise ValueError(f"Training needs wins and losses for the {action} scenario.")
        models["toss_models"][action] = fit_win_model(rows, toss_columns)
        draws = []
        for indices in rng.integers(0, len(rows), (bootstrap_count, len(rows))):
            sample = rows.iloc[indices]
            if sample["win"].nunique() == 2:
                draws.append(fit_win_model(sample, toss_columns))
        models["toss_bootstrap"][action] = draws
    count = min(map(len, models["toss_bootstrap"].values()))
    if count < 10:
        raise ValueError("Too few valid bootstrap replicates. Use a larger training archive.")
    for action in ACTIONS:
        models["toss_bootstrap"][action] = models["toss_bootstrap"][action][:count]
    return models


def evaluate(models, profile, toss, cutoff):
    profile = profile[profile["date"] >= cutoff].copy()
    toss = toss[toss["date"] >= cutoff].copy()
    if profile.empty or toss.empty:
        raise ValueError("Both tasks need at least one match after the test cutoff.")
    results = {
        "test_from": cutoff, "test_through": max(profile["date"]), "profile": [], "toss": [],
        "bootstrap_replicates": len(models["toss_bootstrap"]["bat"]),
    }
    for metric, (event, balls, scale, _) in PROFILE_METRICS.items():
        groups = profile[profile[f"actual_{balls}"] > 0].groupby(["competition", "phase"])
        for (competition, phase), rows in groups:
            weights = rows[f"actual_{balls}"]
            actual = scale * rows[f"actual_{event}"] / weights
            estimates = profile_rate(models["profile_models"][metric], rows,
                                     models["profile_features"], metric)
            results["profile"].append({
                "competition": competition, "phase": phase, "metric": metric, "innings": len(rows),
                "deliveries": int(weights.sum()),
                "model_mae": mean_absolute_error(actual, estimates, sample_weight=weights),
                "venue_mae": mean_absolute_error(actual, rows[f"venue_{metric}"], sample_weight=weights),
            })
    for (competition, action), rows in toss.groupby(["competition", "action"]):
        win = rows["win"]
        estimate = models["toss_models"][action].predict_proba(rows[models["toss_features"]])[:, 1]
        results["toss"].append({
            "competition": competition, "action": action, "matches": len(rows),
            "model_brier": brier_score_loss(win, estimate),
            "venue_brier": brier_score_loss(win, rows["prior"]),
            "model_log_loss": log_loss(win, estimate, labels=[0, 1]),
            "venue_log_loss": log_loss(win, rows["prior"], labels=[0, 1]),
        })
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--output", type=Path, default=Path("artifacts"))
    parser.add_argument("--test-start", type=date.fromisoformat, default=date(2025, 1, 1))
    args = parser.parse_args()
    cutoff = args.test_start.isoformat()
    matches = read_matches(args.data, load_styles(args.data), include_strategy=True)
    print(f"Building phase and matchup features for {len(matches)} matches.", flush=True)
    profile, toss = training_rows(matches)
    with threadpool_limits(limits=1):
        models = fit_models(profile, toss, cutoff, bootstrap_count=80)
        results = evaluate(models, profile, toss, cutoff)
    models["history"] = matches.drop(columns=["venue"]).to_dict("records")
    models["test_starts"] = {competition: cutoff for competition in ARCHIVES}
    args.output.mkdir(parents=True, exist_ok=True)
    temporary = args.output / "strategy_model.joblib.tmp"
    joblib.dump(models, temporary, compress=3)
    temporary.replace(args.output / "strategy_model.joblib")
    (args.output / "strategy_evaluation.json").write_text(json.dumps(results, indent=2) + "\n", encoding="utf-8")
    for row in results["toss"]:
        print(f"{row['competition']} {row['action']}: {row['matches']} matches, "
              f"Brier {row['model_brier']:.3f} vs venue {row['venue_brier']:.3f}")


if __name__ == "__main__":
    main()
