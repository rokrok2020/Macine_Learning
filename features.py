"""Step 3 of the pipeline: turn the sensed table into model features.

Used in two places, with exactly the same code:
- model_training.ipynb  -> on data/raw/sensed_data.csv (training + validation)
- predict.py            -> on the raw test files downloaded into test/

Changes from Part A (following the course staff's feedback):
- The steps live in ONE function, make_features(). In Part A the missing-value
  step was outside prepare_features().
- Missing values are filled only with information from the past: first the
  last known value of the same city (up to MAX_FILL_DAYS back), and only if
  there is none, the median of the same city learned from the TRAINING set
  (saved to models/ and loaded again in predict.py). In Part A the median was
  taken over the whole file, future days included.

Every step looks at the same day or at earlier days of the same city, never
at later days, so no information from the future can enter a feature.
"""

from __future__ import annotations

import numpy as np
import pandas as pd

# The 13 weather codes that occur in the training data (WMO codes), in increasing order
KNOWN_CODES = np.array([0, 1, 2, 3, 51, 53, 55, 61, 63, 65, 71, 73, 75])

# How many days before the first requested day predict.py downloads, so that the
# features of the first day can use earlier days (missing-value fill).
LOOKBACK_DAYS = 7
# The last known value is used for at most this many missing days in a row
MAX_FILL_DAYS = 3

# Removed in Part A: near copies of precipitation_sum and temperature_2m_mean (r = 0.98 / 0.994),
# and the two originals that were replaced by an encoded version
DROPPED = ["rain_sum", "apparent_temperature_mean", "weather_code", "wind_direction_10m_dominant"]

# Collected variables that may have gaps and are filled before encoding
RAW_NUMERIC = [
    "weather_code", "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean",
    "apparent_temperature_mean", "precipitation_sum", "rain_sum", "precipitation_hours",
    "wind_speed_10m_max", "wind_direction_10m_dominant",
    "relative_humidity_2m_mean", "dew_point_2m_mean", "pressure_msl_mean", "cloud_cover_mean",
    "wind_gusts_10m_max", "sunshine_duration", "shortwave_radiation_sum", "et0_fao_evapotranspiration",
]

# Model inputs, in a fixed order (the same order as the columns of final_dataset.csv)
FEATURES = [
    "temperature_2m_max", "temperature_2m_min", "temperature_2m_mean", "precipitation_sum",
    "precipitation_hours", "wind_speed_10m_max", "relative_humidity_2m_mean", "dew_point_2m_mean",
    "pressure_msl_mean", "cloud_cover_mean", "wind_gusts_10m_max", "sunshine_duration",
    "shortwave_radiation_sum", "et0_fao_evapotranspiration",
    "weather_code_rank", "wind_dir_sin", "wind_dir_cos", "month_sin", "month_cos",
]


def city_medians(sensed_train: pd.DataFrame) -> pd.DataFrame:
    """Median of every collected variable per city, learned from the TRAINING rows only."""
    return sensed_train.groupby("location")[RAW_NUMERIC].median()


def fill_missing(sensed: pd.DataFrame, medians: pd.DataFrame | None = None) -> pd.DataFrame:
    """Fill gaps using the past only: last known value of the city, then the training median of the city."""
    out = sensed.sort_values(["location", "date"]).copy()
    cols = [c for c in RAW_NUMERIC if c in out.columns]
    out[cols] = out.groupby("location")[cols].ffill(limit=MAX_FILL_DAYS)
    if medians is not None and out[cols].isna().any().any():
        fallback = medians.reindex(out["location"])[cols].set_axis(out.index)
        out[cols] = out[cols].fillna(fallback)
    return out


def add_target(sensed: pd.DataFrame) -> pd.DataFrame:
    """RainTomorrow = 1 if the next calendar day of the same city has precipitation_sum >= 1.0 mm.

    Rows whose next calendar day is not in the data (the last day of a city or a gap)
    are removed, so no row gets a label from a different date.
    """
    out = sensed.sort_values(["location", "date"]).reset_index(drop=True)
    next_precip = out.groupby("location")["precipitation_sum"].shift(-1)
    next_date = out.groupby("location")["date"].shift(-1)
    has_tomorrow = (next_date - out["date"]).dt.days.eq(1) & next_precip.notna()
    out["RainTomorrow"] = (next_precip >= 1.0).astype(int)
    return out[has_tomorrow].reset_index(drop=True)


def make_features(sensed: pd.DataFrame, medians: pd.DataFrame | None = None) -> pd.DataFrame:
    """Sensed table (location, date, collected variables) -> location, date + FEATURES (+ RainTomorrow if present).

    Works on a training table and on a test table. `medians` comes from city_medians() on the training rows.
    """
    out = sensed.copy()
    out["date"] = pd.to_datetime(out["date"])
    out = fill_missing(out, medians)

    # 1. A mean temperature outside [min, max] is impossible: move it to the nearest allowed value
    out["temperature_2m_mean"] = out["temperature_2m_mean"].clip(lower=out["temperature_2m_min"],
                                                                  upper=out["temperature_2m_max"])

    # 2. weather_code -> its rank among the known codes (0..12). Keeps the order in one column;
    #    an unseen code gets the rank of the closest known code below it
    out["weather_code_rank"] = (np.searchsorted(KNOWN_CODES, out["weather_code"], side="right") - 1).clip(min=0)

    # 3. Wind direction is an angle (359 and 1 degree are neighbours) -> sine and cosine
    angle = np.deg2rad(out["wind_direction_10m_dominant"])
    out["wind_dir_sin"], out["wind_dir_cos"] = np.sin(angle), np.cos(angle)

    # 4. Season from the date, in circular form (December is next to January)
    month = out["date"].dt.month
    out["month_sin"], out["month_cos"] = np.sin(2 * np.pi * month / 12), np.cos(2 * np.pi * month / 12)

    keep = ["location", "date"] + FEATURES + (["RainTomorrow"] if "RainTomorrow" in out.columns else [])
    return out[keep].reset_index(drop=True)


# The 6 cities, in a fixed order, as 0/1 columns (one-hot). Fixed here so that a test file
# with only some of the cities still gets the same columns in the same order.
CITIES = ["berlin", "london", "new_york", "sydney", "tokyo", "vancouver"]
CITY_COLUMNS = [f"city_{c}" for c in CITIES]
MODEL_INPUTS = FEATURES + CITY_COLUMNS


def model_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """FEATURES + the city as 0/1 columns: the input table of every model (training and predict.py)."""
    cities = pd.DataFrame({col: (table["location"] == c).astype(float) for c, col in zip(CITIES, CITY_COLUMNS)},
                          index=table.index)
    return pd.concat([table[FEATURES], cities], axis=1)

# --- End-of-day features of the final model (from hourly data) ---------------------------------------------

# At most this many missing hours in a row are filled with the last known hour of the same city
MAX_FILL_HOURS = 3
EVENING = ["eve_rain_18_23", "eve_rain_21_23", "eve_wet_hours", "eve_cloud", "p_23", "rh_23", "dp_12_23",
           "wind_23", "wind_sin_23", "wind_cos_23"]


def evening_features(hourly: pd.DataFrame) -> pd.DataFrame:
    """sense_hourly() table -> the state of the weather at the end of the day, one row per (location, date).

    Day d uses only the hours 00:00-23:00 of day d. In Open-Meteo the rain at hour h is the rain of the
    hour that ENDS at h, and the daily precipitation_sum is the sum of the values 00:00-23:00. So no rain
    of the next day (the label) can enter. A day with a longer gap in the evening gets missing values,
    and predict.py then uses the daily model for it.
    """
    key = ["location", "date"]
    # One row per hour, also for hours the API did not return, so that a gap is seen as a gap
    index = pd.MultiIndex.from_product([sorted(hourly["location"].unique()),
                                        pd.date_range(hourly["date"].min(), hourly["date"].max()), range(24)],
                                       names=key + ["hour"])
    full = hourly.set_index(key + ["hour"]).reindex(index).astype(float)
    full = full.groupby(level="location").ffill(limit=MAX_FILL_HOURS)       # from the past only
    h = {name: full[name].unstack("hour") for name in full.columns}         # rows = days, columns = hours 0-23

    rain, evening, night = h["precipitation"], list(range(18, 24)), list(range(21, 24))
    angle = np.deg2rad(h["wind_direction_10m"][23])
    out = pd.DataFrame({
        "eve_rain_18_23": rain[evening].sum(axis=1, skipna=False),
        "eve_rain_21_23": rain[night].sum(axis=1, skipna=False),
        "eve_wet_hours": (rain[evening] >= 0.1).sum(axis=1).where(rain[evening].notna().all(axis=1)),
        "eve_cloud": h["cloud_cover"][evening].mean(axis=1, skipna=False),
        "p_23": h["pressure_msl"][23],
        "rh_23": h["relative_humidity_2m"][23],
        "dp_12_23": h["pressure_msl"][23] - h["pressure_msl"][12],
        "wind_23": h["wind_speed_10m"][23],
        "wind_sin_23": np.sin(angle),
        "wind_cos_23": np.cos(angle),
    })
    # Rounded, so that every operating system gets exactly the same numbers
    return (out[EVENING].round(4) + 0.0).reset_index()


def evening_matrix(table: pd.DataFrame) -> pd.DataFrame:
    """model_matrix() + the end-of-day features: the 35 inputs of the final model."""
    return pd.concat([model_matrix(table), table[EVENING]], axis=1)
