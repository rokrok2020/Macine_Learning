"""Experiment, step 1: download HOURLY weather for the 6 cities, 2010-01-01 to 2026-11-24.

Same coordinates, yearly chunks, caching, request counting and retries as data_collection.py
(its functions are used directly). Only the requested variables and the folder differ:
data/raw_hourly/<city>/<city>_<start>_<end>.json. Running it again downloads only missing files.

Run from the project folder:  python hourly_experiment/collect_hourly.py
"""
import sys
import time
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
import data_collection as dc

RAW_HOURLY = BASE_DIR / "data" / "raw_hourly"
HOURLY_VARIABLES = ["precipitation", "cloud_cover", "pressure_msl", "relative_humidity_2m",
                    "wind_speed_10m", "wind_direction_10m"]


def is_complete(payload: dict) -> bool:
    """True if every hourly variable is there and all have the same length."""
    hourly = payload.get("hourly") or {}
    n = len(hourly.get("time", []))
    return not payload.get("error") and n > 0 and all(len(hourly.get(v, [])) == n for v in HOURLY_VARIABLES)


dc.is_complete = is_complete      # dc.fetch and dc.already_downloaded now check the hourly variables


def collect_hourly(only_first: bool = False) -> None:
    limiter = dc.RateLimiter()
    with requests.Session() as session:
        for city, (lat, lon) in dc.LOCATIONS.items():
            folder = RAW_HOURLY / city
            folder.mkdir(parents=True, exist_ok=True)
            for start, end in dc.year_chunks(dc.START_DATE, dc.END_DATE):      # never after 2026-11-24
                out = folder / f"{city}_{start}_{end}.json"
                if dc.already_downloaded(out):
                    continue
                params = {"latitude": lat, "longitude": lon, "start_date": start.isoformat(),
                          "end_date": end.isoformat(), "hourly": ",".join(HOURLY_VARIABLES), "timezone": "auto"}
                tmp = out.with_suffix(".json.part")
                tmp.write_bytes(dc.fetch(session, limiter, params))
                tmp.replace(out)
                print(f"saved {out.name}", flush=True)
                if only_first:
                    return
                time.sleep(dc.PAUSE_BETWEEN_REQUESTS)
    print(f"Done, requests sent: {limiter.total}")


if __name__ == "__main__":
    while True:
        try:
            collect_hourly(only_first="--first" in sys.argv)
            break
        except dc.QuotaExhausted as exc:      # wait as the server asks, then continue with the missing files
            print(f"quota used up, waiting {exc.wait_seconds / 60:.0f} minutes", flush=True)
            time.sleep(exc.wait_seconds + 5)
