"""Experiment, step 2: hourly data -> end-of-day features, one row per (location, date).

Every feature of day d uses only the 24 hours of day d (local time, 00:00 to 23:00).
In Open-Meteo, precipitation at hour h is the rain of the hour that ENDS at h, and the daily
precipitation_sum is the sum of the labels 00:00-23:00 (checked below for every day). So the
rain of 23:00-24:00 belongs to the next day, and is not used here.
"""
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE_DIR))
from sensing import nearest_location

OUTPUT = BASE_DIR / "hourly_experiment" / "evening_features.csv"
EVENING = ["eve_rain_18_23", "eve_rain_21_23", "eve_wet_hours", "eve_cloud", "p_23", "rh_23", "dp_12_23",
           "wind_23", "wind_sin_23", "wind_cos_23"]


def load_hourly(folder: Path) -> pd.DataFrame:
    parts = []
    for path in sorted(Path(folder).rglob("*.json")):
        payload = json.loads(path.read_text(encoding="utf-8"))
        part = pd.DataFrame(payload["hourly"])
        part.insert(0, "location", nearest_location(payload["latitude"], payload["longitude"]))
        parts.append(part)
    df = pd.concat(parts, ignore_index=True)
    time = pd.to_datetime(df.pop("time"))
    df["date"], df["hour"] = time.dt.normalize(), time.dt.hour
    assert not df.duplicated(["location", "date", "hour"]).any()
    return df.sort_values(["location", "date", "hour"]).reset_index(drop=True)


def evening_features(hourly: pd.DataFrame) -> pd.DataFrame:
    key = ["location", "date"]
    values = [c for c in hourly.columns if c not in key + ["hour"]]
    hourly = hourly.copy()
    hourly[values] = hourly.groupby("location")[values].ffill()      # gaps: from the past only

    evening = hourly[hourly["hour"] >= 18]
    at = {h: hourly[hourly["hour"] == h].set_index(key) for h in (12, 23)}
    out = pd.DataFrame({
        "eve_rain_18_23": evening.groupby(key)["precipitation"].sum(),
        "eve_rain_21_23": evening[evening["hour"] >= 21].groupby(key)["precipitation"].sum(),
        "eve_wet_hours": (evening["precipitation"] >= 0.1).groupby([evening["location"], evening["date"]]).sum(),
        "eve_cloud": evening.groupby(key)["cloud_cover"].mean(),
    })
    out["p_23"] = at[23]["pressure_msl"]
    out["rh_23"] = at[23]["relative_humidity_2m"]
    out["dp_12_23"] = at[23]["pressure_msl"] - at[12]["pressure_msl"]
    out["wind_23"] = at[23]["wind_speed_10m"]
    angle = np.deg2rad(at[23]["wind_direction_10m"])
    out["wind_sin_23"], out["wind_cos_23"] = np.sin(angle), np.cos(angle)
    return out[EVENING].reset_index()


if __name__ == "__main__":
    hourly = load_hourly(BASE_DIR / "data" / "raw_hourly")
    print(f"hourly rows: {len(hourly):,}, {hourly['date'].min().date()} to {hourly['date'].max().date()}, "
          f"missing values: {int(hourly.isna().sum().sum())}")
    assert hourly["date"].max() <= pd.Timestamp("2026-11-24")
    assert hourly.groupby(["location", "date"]).size().eq(24).all()

    # Check that the hours are aligned with our daily table: a shift of one hour would leak tomorrow's rain
    daily = pd.read_csv(BASE_DIR / "data" / "raw" / "sensed_data.csv", parse_dates=["date"])
    total = hourly.groupby(["location", "date"])["precipitation"].sum().rename("hourly_sum").reset_index()
    check = daily.merge(total, on=["location", "date"], how="outer", validate="one_to_one")
    gap = (check["hourly_sum"] - check["precipitation_sum"]).abs()
    print(f"days compared: {len(check):,}; sum of 24 hours differs from precipitation_sum by > 0.05 mm on "
          f"{int((gap > 0.05).sum())} days, missing on {int(gap.isna().sum())}, largest gap {gap.max():.2f}")
    if (gap > 0.05).any():
        bad = check[gap > 0.05]
        print(bad.groupby(["location", bad["date"].dt.year]).size().to_string())

    features = evening_features(hourly)
    features.to_csv(OUTPUT, index=False, float_format="%.6g")
    print(f"saved {OUTPUT.name}: {features.shape}, missing: {int(features.isna().sum().sum())}")
