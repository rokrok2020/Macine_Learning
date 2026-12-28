"""Final predictions for Part B (grading entry point).

    python predict.py --start 2026-12-01 --end 2026-12-14 --out predictions.csv

1. Downloads the raw data of the 6 locations for [start - LOOKBACK_DAYS, end] into
   test/<start>_<end>/ (daily) and test/<start>_<end>_hourly/ (hourly) with the same code that collected the training data
   (data_collection.collect). Nothing after `end` is downloaded: the next day's
   precipitation is the label, so fetching it would leak the answer.
2. sensing -> features (make_features for the daily data, evening_features for the hourly data),
   with the city medians learned from the training set (models/city_medians.csv).
3. Classification with the saved models. No training here.
   - models/model_evening.joblib: the final model, daily + end-of-day features.
   - models/model.joblib: the backup, daily features only. Used for a day without hourly data, or
     for all days if the hourly download fails, so the run never stops because of it.
4. Writes out_csv with the header id,prediction: one row for every location and
   every day in [start, end], id = <location>_<YYYY-MM-DD>, prediction = 0/1.
   A day the API returned nothing for still gets a row (see FALLBACK below).
"""

from __future__ import annotations

import argparse
import re
from datetime import datetime, timezone
from pathlib import Path

import joblib
import pandas as pd

from data_collection import LOCATIONS, collect
from features import EVENING, FEATURES, LOOKBACK_DAYS, evening_features, evening_matrix, make_features, model_matrix
import ensemble  # noqa: F401  (the saved model may be an ensemble.SoftVote; joblib needs the class importable)
from sensing import sense, sense_hourly

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
# Prediction for a day with no usable data at all: the majority class of the training set (no rain)
FALLBACK = 0


def download(fetch_start: str, end, raw_dir: Path, kind: str = "daily") -> None:
    """collect() for [fetch_start, end], never past the last day the API accepts.

    The archive refuses an end_date after today (HTTP 400, "out of allowed range"). If the
    requested range reaches past it, the download stops at the last allowed day, and the
    days after it get rows with FALLBACK predictions instead of the whole run failing.
    """
    fetch_end = min(end, datetime.now(timezone.utc).date())
    try:
        collect(fetch_start, fetch_end.isoformat(), raw_dir, kind)
    except ValueError as exc:  # HTTP 400: read the allowed range from the message and try once more
        allowed = re.findall(r"\d{4}-\d{2}-\d{2}", str(exc))
        if not allowed or allowed[-1] >= fetch_end.isoformat():
            raise
        collect(fetch_start, allowed[-1], raw_dir, kind)


def add_evening(table: pd.DataFrame, fetch_start: str, end, raw_dir: Path) -> pd.DataFrame:
    """Join the end-of-day features; on ANY problem with the hourly data they stay missing (-> backup model)."""
    try:
        download(fetch_start, end, raw_dir, kind="hourly")
        evening = evening_features(sense_hourly(raw_dir))
        return table.merge(evening, on=["location", "date"], how="left", validate="one_to_one")
    except Exception as exc:
        print(f"WARNING: no hourly data ({exc.__class__.__name__}: {str(exc)[:200]}). Using the daily model.")
        return table.assign(**{name: float("nan") for name in EVENING})


def predict(start_date: str, end_date: str, out_csv: str = "predictions.csv") -> pd.DataFrame:
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    fetch_start = (start - pd.Timedelta(days=LOOKBACK_DAYS)).date().isoformat()
    raw_dir = BASE_DIR / "test" / f"{start.date()}_{end.date()}"
    download(fetch_start, end.date(), raw_dir)

    medians = pd.read_csv(MODEL_DIR / "city_medians.csv", index_col="location")
    features = make_features(sense(raw_dir), medians)

    # One row for every (location, day) in the range, even if the API returned nothing for it
    grid = pd.MultiIndex.from_product([sorted(LOCATIONS), pd.date_range(start, end, freq="D")],
                                      names=["location", "date"]).to_frame(index=False)
    table = grid.merge(features, on=["location", "date"], how="left")

    table = add_evening(table, fetch_start, end.date(), raw_dir.with_name(raw_dir.name + "_hourly"))

    usable = table[FEATURES].notna().all(axis=1)
    has_evening = usable & table[EVENING].notna().all(axis=1)
    daily_only = usable & ~has_evening
    table["prediction"] = FALLBACK
    for rows, file, inputs in [(has_evening, "model_evening.joblib", evening_matrix), (daily_only, "model.joblib", model_matrix)]:
        if rows.any():
            model = joblib.load(MODEL_DIR / file)
            table.loc[rows, "prediction"] = model.predict(inputs(table.loc[rows])).astype(int)

    out = pd.DataFrame({"id": table["location"] + "_" + table["date"].dt.strftime("%Y-%m-%d"),
                        "prediction": table["prediction"].astype(int)})
    out.to_csv(out_csv, index=False)
    print(f"Wrote {len(out)} predictions to {out_csv}: {int(has_evening.sum())} by the final model, "
          f"{int(daily_only.sum())} by the daily backup model, {int((~usable).sum())} without data -> {FALLBACK}")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict RainTomorrow for every location and day in a date range.")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last day (inclusive), YYYY-MM-DD")
    parser.add_argument("--out", default="predictions.csv")
    args = parser.parse_args()
    predict(args.start, args.end, args.out)
