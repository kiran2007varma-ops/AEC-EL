"""Download source archives or build a daily weather table from venue coordinates."""

import argparse
import csv
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import urlencode
from urllib.request import urlopen
from zipfile import BadZipFile, ZipFile
from shutil import copyfileobj

from cricket_data import ARCHIVES, WEATHER, csv_rows, venue_key


PLAYER_URL = "https://robjhyndman.r-universe.dev/cricketdata/data/player_meta/csv"
API_FIELDS = ("temperature_2m_mean", "relative_humidity_2m_mean", "wind_speed_10m_mean",
              "cloud_cover_mean", "precipitation_sum")


def download(url, path):
    if path.exists():
        if path.suffix != ".zip":
            if path.stat().st_size:
                return
        else:
            try:
                with ZipFile(path):
                    return
            except (OSError, BadZipFile):
                pass
    temporary = path.with_suffix(path.suffix + ".part")
    with urlopen(url, timeout=90) as response, temporary.open("wb") as handle:
        copyfileobj(response, handle)
    if path.suffix == ".zip":
        with ZipFile(temporary):
            pass
    temporary.replace(path)


def venue_weather(venue, start, end):
    parameters = {
        "latitude": venue["latitude"], "longitude": venue["longitude"],
        "start_date": start, "end_date": end, "timezone": "auto", "daily": ",".join(API_FIELDS),
    }
    url = "https://archive-api.open-meteo.com/v1/archive?" + urlencode(parameters)
    with urlopen(url, timeout=60) as response:
        data = json.load(response)["daily"]
    return [
        [venue["venue"], day, *(data[field][index] for field in API_FIELDS)]
        for index, day in enumerate(data["time"])
        if all(data[field][index] is not None for field in API_FIELDS)
    ]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", choices=("matches", "weather"))
    parser.add_argument("--data", type=Path, default=Path("data"))
    parser.add_argument("--venues", type=Path, default=Path("venues.csv"))
    parser.add_argument("--start", default="2005-01-01")
    parser.add_argument("--end", help="Last observation date for the weather archive")
    args = parser.parse_args()
    args.data.mkdir(parents=True, exist_ok=True)
    with ThreadPoolExecutor(max_workers=4) as pool:
        if args.source == "matches":
            sources = [(f"https://cricsheet.org/downloads/{name}", args.data / name)
                       for name in ARCHIVES.values()]
            sources.append((PLAYER_URL, args.data / "player_meta.csv"))
            list(pool.map(lambda source: download(*source), sources))
            return
        if not args.end:
            parser.error("weather requires --end YYYY-MM-DD")
        venues = {venue_key(row["venue"]): row for row in csv_rows(args.venues)}
        tasks = [pool.submit(venue_weather, row, args.start, args.end) for row in venues.values()]
        target = args.data / "weather.csv"
        temporary = target.with_suffix(".csv.part")
        written = failures = 0
        with temporary.open("w", newline="", encoding="utf-8") as output:
            writer = csv.writer(output)
            writer.writerow(["venue", "date", *WEATHER])
            for venue, task in zip(venues.values(), tasks):
                try:
                    rows = task.result()
                except (OSError, ValueError, KeyError) as error:
                    print(f"Weather unavailable for {venue['venue']}: {error}", flush=True)
                    failures += 1
                    continue
                writer.writerows(rows)
                written += len(rows)
        if not written:
            raise RuntimeError("No weather observations were downloaded.")
        temporary.replace(target)
        print(f"Wrote {written} venue-days from {len(tasks) - failures} venues to {target}.")


if __name__ == "__main__":
    main()
