"""Pre-toss pitch profiles and matchup-specific batting-order scenarios."""

import math
from collections import Counter, defaultdict, deque
from pathlib import Path

import numpy as np
import pandas as pd

from cricket_data import PHASES, average, venue_key


STRATEGY_MODEL = Path(__file__).resolve().parent / "artifacts" / "strategy_model.joblib"
PROFILE_METRICS = {
    "scoring": ("runs", "legal", 6, (7, 7.5, 9)),
    "pace": ("pace_wickets", "pace_balls", 100, (4, 5, 8)),
    "spin": ("spin_wickets", "spin_balls", 100, (4, 5, 8)),
}
ACTIONS = ("bat", "field")


class StrategyHistory:
    def __init__(self):
        self.competition = defaultdict(lambda: deque(maxlen=300))
        self.venue = defaultdict(lambda: deque(maxlen=30))
        self.batting = defaultdict(lambda: deque(maxlen=15))
        self.bowling = defaultdict(lambda: deque(maxlen=15))
        self.form = defaultdict(lambda: deque(maxlen=20))

    def update(self, row):
        competition = row["competition"]
        batting, bowling = row["batting"], row["bowling"]
        self.competition[competition].append(row)
        self.venue[competition, row["ground"]].append(row)
        self.batting[competition, batting].append(row)
        self.bowling[competition, bowling].append(row)
        if np.isfinite(row["bat_won"]):
            self.form[competition, batting].append(row["bat_won"])
            self.form[competition, bowling].append(1 - row["bat_won"])

    def context(self, day, competition, ground, teams):
        reference, venue = self.competition[competition], self.venue[competition, ground]
        season = int(day[:4])
        month = int(day[5:7]) * math.tau / 12
        shared = {"ipl": int(competition == "IPL"), "year": season - 2020,
                  "month_sin": math.sin(month), "month_cos": math.cos(month),
                  "venue_matches": len(venue)}
        run_prior = average(reference, "runs", 150, 8)
        batting = [average(self.batting[competition, team], "runs", run_prior, 6) for team in teams]
        bowling = [average(self.bowling[competition, team], "runs", run_prior, 6) for team in teams]
        form = [(sum(results) + 4) / (len(results) + 8)
                for results in (self.form[competition, teams[0]], self.form[competition, teams[1]])]
        profile = shared | {
            "batting_pair": sum(batting) / 2 - run_prior,
            "bowling_pair": sum(bowling) / 2 - run_prior,
            "batting_gap": abs(batting[0] - batting[1]),
            "bowling_gap": abs(bowling[0] - bowling[1]),
        }
        decisive = [row["bat_won"] for row in venue if np.isfinite(row["bat_won"])]
        toss = shared | {
            "form_edge": form[0] - form[1],
            "batting_edge": batting[0] - batting[1],
            "bowling_edge": bowling[1] - bowling[0],
            "venue_batting_win_rate": (sum(decisive) + 5) / (len(decisive) + 10),
        }
        return profile, toss, venue, reference


def phase_features(venue, reference, phase):
    features = {"powerplay": int(phase == 0), "death": int(phase == 2)}
    venue_phases = [row["phases"][phase] for row in venue]
    reference_phases = [row["phases"][phase] for row in reference]
    for metric, (events, balls, scale, defaults) in PROFILE_METRICS.items():
        ref_balls = sum(row[balls] for row in reference_phases)
        league_rate = (scale * sum(row[events] for row in reference_phases)
                       + 120 * defaults[phase]) / (ref_balls + 120)
        venue_balls = sum(row[balls] for row in venue_phases)
        features[f"league_{metric}"] = league_rate
        features[f"venue_{metric}"] = (scale * sum(row[events] for row in venue_phases)
                                       + 120 * league_rate) / (venue_balls + 120)
        features[f"venue_{metric}_balls"] = venue_balls
    return features


def choice_support(venue, reference):
    counts = Counter()
    wins = Counter()
    for row in venue:
        if np.isfinite(row["toss_won_match"]):
            counts[row["toss_action"]] += 1
            wins[row["toss_action"]] += row["toss_won_match"]
    priors = {}
    for action in ACTIONS:
        outcomes = [row["toss_won_match"] for row in reference
                    if row["toss_action"] == action and np.isfinite(row["toss_won_match"])]
        league_rate = (sum(outcomes) + 5) / (len(outcomes) + 10)
        priors[action] = (wins[action] + 10 * league_rate) / (counts[action] + 10)
    return dict.fromkeys(ACTIONS, 0) | dict(counts), priors


def feature_rows(history, day, competition, ground, teams):
    profile, toss, venue, reference = history.context(day, competition, ground, teams)
    phases = [phase_features(venue, reference, phase) for phase in range(len(PHASES))]
    counts, priors = choice_support(venue, reference)
    for phase, features in enumerate(phases):
        toss[f"phase_{phase}_scoring"] = features["venue_scoring"] - features["league_scoring"]
        for style in ("pace", "spin"):
            toss[f"phase_{phase}_{style}"] = features[f"venue_{style}"] - features[f"league_{style}"]
    return [profile | features for features in phases], toss, counts, priors


def profile_rate(model, frame, columns, metric):
    estimate = frame[f"venue_{metric}"].to_numpy() + model.predict(frame[columns])
    return np.clip(estimate, 0, None if metric == "scoring" else 100)


def strategy_snapshot(bundle, day, competition, venue, teams, captain):
    """Return phase estimates and two scenarios for the chosen toss-winning team."""
    start = bundle["test_starts"].get(competition)
    if not start or day < start:
        return None
    if len(teams) != 2 or teams[0] == teams[1] or captain not in teams:
        raise ValueError("Choose two distinct teams and one of them as the toss winner.")

    opponent = teams[1] if captain == teams[0] else teams[0]
    history = StrategyHistory()
    for row in bundle["history"]:
        if row["date"] >= day:
            break
        if row["competition"] == competition:
            history.update(row)
    phase_rows, toss, counts, _ = feature_rows(
        history, day, competition, venue_key(venue), (captain, opponent))
    frame = pd.DataFrame(phase_rows)
    for metric, model in bundle["profile_models"].items():
        frame[metric] = profile_rate(model, frame, bundle["profile_features"], metric)
    profiles = [{
        "phase": name,
        **{metric: float(frame.at[i, metric]) for metric in PROFILE_METRICS},
        **{f"typical_{metric}": float(frame.at[i, f"league_{metric}"]) for metric in PROFILE_METRICS},
        **{f"{metric}_balls": int(frame.at[i, f"venue_{metric}_balls"]) for metric in PROFILE_METRICS},
    } for i, name in enumerate(PHASES)]

    context = pd.DataFrame([toss], columns=bundle["toss_features"])
    probabilities = {action: float(bundle["toss_models"][action].predict_proba(context)[0, 1])
                     for action in ACTIONS}
    draws = {action: np.array([model.predict_proba(context)[0, 1]
                              for model in bundle["toss_bootstrap"][action]]) for action in ACTIONS}
    edge = probabilities["bat"] - probabilities["field"]
    edge_range = np.quantile(draws["bat"] - draws["field"], (0.05, 0.95)).tolist()
    team_counts = {team: len(history.form[competition, team]) for team in (captain, opponent)}
    direction = "Bat first" if edge > 0 else "Field first"
    if min(counts.values()) < 5:
        suggestion = "Limited venue evidence"
    elif min(team_counts.values()) < 5:
        suggestion = "Limited matchup evidence"
    elif abs(edge) < 0.03:
        suggestion = "Little estimated difference"
    elif (edge > 0 and edge_range[0] > 0) or (edge < 0 and edge_range[1] < 0):
        suggestion = direction
    else:
        suggestion = f"Lean {direction.lower()}"
    return {"profile": profiles, "toss": {
        "team": captain, "opponent": opponent, "probabilities": probabilities,
        "venue_counts": counts, "team_counts": team_counts,
        "edge": edge, "edge_range": edge_range, "suggestion": suggestion,
    }}
