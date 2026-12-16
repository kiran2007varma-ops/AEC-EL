"""Cricsheet ingestion and features available before the toss."""

import csv
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path
from zipfile import ZipFile

import numpy as np
import pandas as pd


ARCHIVES = {"IPL": "ipl_json.zip", "T20I": "t20s_male_json.zip"}
CLASSES = ("Batting-friendly", "Balanced", "Pace-assisting", "Spin-assisting")
WEATHER = ("temperature_c", "humidity_pct", "wind_kmh", "cloud_pct", "rain_mm")
PHASES = ("Powerplay", "Middle overs", "Death overs")
WICKET_KINDS = {"bowled", "caught", "caught and bowled", "lbw", "stumped", "hit wicket"}
ALIASES = {
    "Delhi Daredevils": "Delhi Capitals",
    "Kings XI Punjab": "Punjab Kings",
    "Royal Challengers Bangalore": "Royal Challengers Bengaluru",
    "Rising Pune Supergiants": "Rising Pune Supergiant",
}


def csv_rows(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as handle:
        return list(csv.DictReader(handle))


def bowling_type(style):
    style = style.casefold()
    pace = re.search(r"\b(fast|medium|seam)\b", style)
    spin = re.search(r"\b(spin|orthodox|wrist|break|chinaman|googly|unorthodox)\b", style)
    if bool(pace) != bool(spin):
        return "pace" if pace else "spin"
    return ""


def load_styles(folder, style_file=None):
    if style_file:
        rows = csv_rows(style_file)
        styles = {r["identifier"].strip(): r["bowling_type"].strip().lower() for r in rows}
        return {key: value for key, value in styles.items() if key and value in {"pace", "spin"}}

    styles = {}
    for row in csv_rows(folder / "player_meta.csv"):
        style = bowling_type(row["bowling_style"] or "")
        if row["cricsheet_id"] and style:
            styles[row["cricsheet_id"]] = style
    if not styles:
        raise ValueError("The bowling metadata did not match any Cricsheet registry IDs.")
    return styles


def venue_key(venue):
    # The suffix is often a city added to the same ground name in newer records.
    venue = venue.split(",", 1)[0].strip().casefold()
    venue = re.sub(r"\bm\.?\s*(?:a\.?\s*)?(?=chinnaswamy)", "", venue)
    venue = re.sub(r"\bm\.?\s*a\.?\s*(?=chidambaram)", "", venue)
    venue = re.sub(r"\barun jaitley stadium\b", "feroz shah kotla", venue)
    venue = re.sub(r"\bmotera\b", "", venue)
    return " ".join(re.findall(r"\w+", venue))


def summarize(match, competition, match_id, styles, include_strategy=False):
    info = match["info"]
    outcome = info["outcome"]
    innings = match.get("innings", [])
    if (info.get("overs") != 20 or info.get("balls_per_over") != 6
            or not info.get("venue") or len(innings) < 2
            or len(info["dates"]) != 1 or outcome.get("method")
            or not (outcome.get("winner") or outcome.get("result") == "tie")):
        return None

    first = innings[0]
    if first.get("miscounted_overs") or first.get("forfeited") or first.get("declared"):
        return None
    runs = sum(first.get("penalty_runs", {}).values())
    legal = boundaries = wickets = pace_balls = spin_balls = pace_wickets = spin_wickets = credited = 0
    registry = info.get("registry", {}).get("people", {})
    if include_strategy:
        phases = [{key: 0 for key in ("runs", "legal", "pace_balls", "spin_balls",
                                     "pace_wickets", "spin_wickets")} for _ in PHASES]
    for over in first["overs"]:
        if include_strategy:
            phase = phases[0 if over["over"] < 6 else 1 if over["over"] < 15 else 2]
        for ball in over["deliveries"]:
            runs += ball["runs"]["total"]
            extras = ball.get("extras", {})
            fair = not (extras.get("wides") or extras.get("noballs"))
            legal += fair
            boundaries += bool(fair and ball["runs"]["batter"] in (4, 6)
                               and not ball["runs"].get("non_boundary"))
            dismissals = [w["kind"] for w in ball.get("wickets", [])]
            wickets += sum(kind not in {"retired hurt", "retired not out"} for kind in dismissals)
            bowler_wickets = sum(kind in WICKET_KINDS for kind in dismissals)
            credited += bowler_wickets
            style = styles.get(registry.get(ball["bowler"]))
            if style == "pace":
                pace_balls += fair
                pace_wickets += bowler_wickets
            elif style == "spin":
                spin_balls += fair
                spin_wickets += bowler_wickets
            if include_strategy:
                phase["runs"] += ball["runs"]["total"]
                phase["legal"] += fair
                if fair and style in ("pace", "spin"):
                    phase[f"{style}_balls"] += 1
                    phase[f"{style}_wickets"] += bowler_wickets

    if legal == 0 or (legal != 120 and wickets < 10):
        return None
    batting = first["team"]
    bowling = next(name for name in info["teams"] if name != batting)
    result = {
        "match_id": match_id, "date": info["dates"][0], "competition": competition,
        "venue": info["venue"], "ground": venue_key(info["venue"]),
        "batting": ALIASES.get(batting, batting), "bowling": ALIASES.get(bowling, bowling),
        "runs": runs, "rate": runs * 6 / legal, "boundaries": boundaries / legal,
        "wickets": wickets, "legal": legal, "pace_balls": pace_balls, "spin_balls": spin_balls,
        "pace_wickets": pace_wickets, "spin_wickets": spin_wickets, "credited": credited,
        "bat_won": int(outcome["winner"] == batting) if "winner" in outcome else np.nan,
    }
    if include_strategy:
        toss = info.get("toss", {})
        toss_team, decision = toss.get("winner"), toss.get("decision")
        valid_toss = (not toss.get("uncontested") and decision in ("bat", "field")
                      and toss_team in info["teams"] and (toss_team == batting) == (decision == "bat"))
        result.update(
            phases=phases,
            toss_action=decision if valid_toss else None,
            toss_team=ALIASES.get(toss_team, toss_team) if valid_toss else None,
            toss_won_match=int(outcome["winner"] == toss_team) if valid_toss and outcome.get("winner") else np.nan,
        )
    return result


def read_matches(folder, styles, include_strategy=False):
    rows, seen = [], set()
    for competition, filename in ARCHIVES.items():
        with ZipFile(folder / filename) as archive:
            for member in archive.namelist():
                if not member.endswith(".json"):
                    continue
                match_id = Path(member).stem
                if match_id in seen:
                    continue
                seen.add(match_id)
                row = summarize(json.loads(archive.read(member)), competition, match_id, styles, include_strategy)
                if row is not None:
                    rows.append(row)
    return pd.DataFrame(rows).sort_values(["date", "match_id"]).reset_index(drop=True)


def proxy_label(row, reference, threshold=0.55):
    if len(reference) < 50:
        return None
    z_scores = []
    for name in ("rate", "boundaries"):
        values = [past[name] for past in reference]
        z_scores.append((row[name] - np.mean(values)) / max(np.std(values), 1e-6))
    scoring = np.mean(z_scores)
    if scoring >= threshold:
        return CLASSES[0]
    if scoring > -threshold:
        return CLASSES[1]

    # A slow-scoring innings needs sufficient style coverage for a pace/spin label.
    known_balls = row["pace_balls"] + row["spin_balls"]
    known_wickets = row["pace_wickets"] + row["spin_wickets"]
    if (known_balls < 0.75 * row["legal"] or known_wickets < 3
            or known_wickets < 0.75 * row["credited"]):
        return None
    # Shrink each style's wicket rate toward the innings-level wicket rate using
    # 18 pseudo-deliveries. A part-timer's short spell should carry limited weight.
    wicket_rate = known_wickets / known_balls
    pace_rate = (row["pace_wickets"] + 18 * wicket_rate) / (row["pace_balls"] + 18)
    spin_rate = (row["spin_wickets"] + 18 * wicket_rate) / (row["spin_balls"] + 18)
    if row["pace_balls"] >= 12 and row["pace_wickets"] >= 2 and pace_rate - spin_rate >= 0.015:
        return CLASSES[2]
    if row["spin_balls"] >= 12 and row["spin_wickets"] >= 2 and spin_rate - pace_rate >= 0.015:
        return CLASSES[3]
    return None


def average(rows, feature, fallback, weight):
    return (sum(row[feature] for row in rows) + weight * fallback) / (len(rows) + weight)


class History:
    def __init__(self):
        self.competition = defaultdict(lambda: deque(maxlen=300))
        self.venue = defaultdict(lambda: deque(maxlen=30))
        self.batting = defaultdict(lambda: deque(maxlen=15))
        self.bowling = defaultdict(lambda: deque(maxlen=15))

    def update(self, row):
        competition = row["competition"]
        self.competition[competition].append(row)
        self.venue[competition, row["ground"]].append(row)
        self.batting[competition, row["batting"]].append(row)
        self.bowling[competition, row["bowling"]].append(row)

    def features(self, day, competition, ground, team_a, team_b):
        reference = self.competition[competition]
        venue = self.venue[competition, ground]
        month = int(day[5:7])
        features = {
            "ipl": int(competition == "IPL"), "season_year": int(day[:4]),
            "month_sin": math.sin(month * math.tau / 12), "month_cos": math.cos(month * math.tau / 12),
            "venue_matches": len(venue),
        }
        for stat, default in (("runs", 150), ("rate", 7.5), ("boundaries", 0.16), ("wickets", 6)):
            comp_mean = average(reference, stat, default, 3)
            features[f"competition_{stat}"] = comp_mean
            features[f"venue_{stat}"] = average(venue, stat, comp_mean, 8)

        recent = list(venue)[-8:]
        features["venue_recent_runs"] = average(recent, "runs", features["venue_runs"], 4)
        for role, history in (("batting", self.batting), ("bowling", self.bowling)):
            means = [average(history[competition, team], "runs", features["competition_runs"], 6)
                     for team in (team_a, team_b)]
            features[f"{role}_pair_mean"] = np.mean(means)
            features[f"{role}_pair_gap"] = abs(means[0] - means[1])

        labeled_reference = [row for row in reference if isinstance(row["label"], str)]
        labeled_venue = [row for row in venue if isinstance(row["label"], str)]
        for label, slug in zip(CLASSES, ("batting", "balanced", "pace", "spin")):
            comp_prior = (sum(row["label"] == label for row in reference) + 1) / (
                len(labeled_reference) + 4)
            features[f"venue_prior_{slug}"] = (
                sum(row["label"] == label for row in labeled_venue) + 10 * comp_prior
            ) / (len(labeled_venue) + 10)
        total_balls = sum(row["spin_balls"] + row["pace_balls"] for row in venue)
        features["venue_spin_ball_share"] = (sum(row["spin_balls"] for row in venue) + 150) / (
            total_balls + 500)
        return features


def make_features(matches, threshold=0.55):
    history = History()
    output = []
    for day, date_group in matches.groupby("date", sort=True):
        batch = []
        for row in date_group.to_dict("records"):
            competition = row["competition"]
            row["label"] = proxy_label(row, history.competition[competition], threshold)
            features = history.features(day, competition, row["ground"], row["batting"], row["bowling"])
            output.append(row | features)
            batch.append(row)
        # Start times are absent in the archives. No result from the same date can enter a forecast.
        for row in batch:
            history.update(row)
    return pd.DataFrame(output)


def match_features(history_rows, day, competition, ground, team_a, team_b):
    history = History()
    for row in history_rows:
        if row["date"] >= day:
            break
        history.update(row)
    return history, history.features(day, competition, ground, team_a, team_b)
