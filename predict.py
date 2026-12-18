"""Final predictions for Part B (grading entry point).

    python predict.py --start 2026-12-01 --end 2026-12-14 --out predictions.csv

1. Downloads the raw data of the 6 locations for [start - LOOKBACK_DAYS, end] into
   test/<start>_<end>/ with the same code that collected the training data
   (data_collection.collect). Nothing after `end` is downloaded: the next day's
   precipitation is the label, so fetching it would leak the answer.
2. sensing -> features (sensing.sense, features.make_features), with the
   city medians learned from the training set (models/city_medians.csv).
3. Classification with the saved model (models/model.joblib). No training here.
4. Writes out_csv with the header id,prediction: one row for every location and
   every day in [start, end], id = <location>_<YYYY-MM-DD>, prediction = 0/1.
   A day the API returned nothing for still gets a row (see FALLBACK below).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import joblib
import pandas as pd

from data_collection import LOCATIONS, collect
from features import FEATURES, LOOKBACK_DAYS, make_features, model_matrix
from sensing import sense

BASE_DIR = Path(__file__).resolve().parent
MODEL_DIR = BASE_DIR / "models"
# Prediction for a day with no usable data at all: the majority class of the training set (no rain)
FALLBACK = 0


def predict(start_date: str, end_date: str, out_csv: str = "predictions.csv") -> pd.DataFrame:
    start, end = pd.Timestamp(start_date), pd.Timestamp(end_date)
    fetch_start = (start - pd.Timedelta(days=LOOKBACK_DAYS)).date().isoformat()
    raw_dir = BASE_DIR / "test" / f"{start.date()}_{end.date()}"
    collect(fetch_start, end.date().isoformat(), raw_dir)

    medians = pd.read_csv(MODEL_DIR / "city_medians.csv", index_col="location")
    features = make_features(sense(raw_dir), medians)

    # One row for every (location, day) in the range, even if the API returned nothing for it
    grid = pd.MultiIndex.from_product([sorted(LOCATIONS), pd.date_range(start, end, freq="D")],
                                      names=["location", "date"]).to_frame(index=False)
    table = grid.merge(features, on=["location", "date"], how="left")

    model = joblib.load(MODEL_DIR / "model.joblib")
    usable = table[FEATURES].notna().all(axis=1)
    table["prediction"] = FALLBACK
    if usable.any():
        table.loc[usable, "prediction"] = model.predict(model_matrix(table.loc[usable])).astype(int)

    out = pd.DataFrame({"id": table["location"] + "_" + table["date"].dt.strftime("%Y-%m-%d"),
                        "prediction": table["prediction"].astype(int)})
    out.to_csv(out_csv, index=False)
    print(f"Wrote {len(out)} predictions to {out_csv} ({int((~usable).sum())} rows without data -> {FALLBACK})")
    return out


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict RainTomorrow for every location and day in a date range.")
    parser.add_argument("--start", required=True, help="first day, YYYY-MM-DD")
    parser.add_argument("--end", required=True, help="last day (inclusive), YYYY-MM-DD")
    parser.add_argument("--out", default="predictions.csv")
    args = parser.parse_args()
    predict(args.start, args.end, args.out)
