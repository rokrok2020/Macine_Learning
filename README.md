Group: 61

# Machine Learning 364-1-1811 - Project Part B (built on Part A)

Predicts **RainTomorrow** (at least 1.0 mm of precipitation tomorrow) for London, New York, Sydney, Berlin, Tokyo and Vancouver from today's daily weather (Open-Meteo Historical Weather API).

## Python version and run command
- **Python 3.11.** Install the pinned packages in a clean environment:
  ```
  python3.11 -m venv .venv
  .venv/bin/pip install -r requirements.txt          # Windows: .venv\Scripts\pip install -r requirements.txt
  ```
- **Final predictions** (no training; loads `models/model_evening.joblib`, and `models/model.joblib` as a backup):
  ```
  python predict.py --start YYYY-MM-DD --end YYYY-MM-DD --out predictions.csv
  ```
  Downloads the 6 locations for the range (plus 7 earlier days, used only to fill missing values from the past) into `test/`, daily and hourly data, runs sensing -> features -> the saved model, and writes `id,prediction` with one row for every location and day (`id` = `<location>_<YYYY-MM-DD>`, local date, `timezone=auto`). A day without hourly data is predicted by the backup model (daily data only). A day without any data gets 0 (the majority class). The download never asks for a day after the last one the API accepts.

## Pipeline
```
Open-Meteo API -> data_collection.py -> data/raw/<city>/*.json
               -> sensing.py         -> data/raw/sensed_data.csv
               -> model_training.ipynb (features.py) -> data/processed/final_dataset.csv, models/
               (hourly data: data/raw_hourly/<city>/*.json -> section 7.2 -> ten end-of-day columns)
predict.py: data_collection.collect -> sensing.sense -> features.make_features -> models/model.joblib
```

## Files
| File | Role |
|---|---|
| `data_collection.py` | Downloads the raw JSON (one request per city and year, 2010-01-01 to **2026-11-24**, the last day allowed). `collect(start, end, folder)` is also used by `predict.py`. |
| `data/raw_hourly/` | Hourly data of the same cities and dates, used only for the end-of-day features of the final model. |
| `sensing.py` | Merges the raw JSON files of a folder into one table (city taken from the coordinates). |
| `features.py` | All data preparation in one function, `make_features`, used by the notebook and by `predict.py`. Same steps as Part A, except missing values, which are now filled from the past only: the last known value of the city (up to 3 days), then the city median of the **training set** (`models/city_medians.csv`). |
| `training_common.py` | Shared setup of every model: time split, tuning folds inside the training set, metric, evaluation, baselines. |
| `ensemble.py` | `SoftVote`, the averaging ensemble of the chosen model (must be importable to load the model). |
| `model_training.ipynb` | Sections 1-7 of the report, with outputs: rebuilding `final_dataset.csv`, split and folds, decision tree, neural network, K-Means, naive Bayes, the extra Gradient Boosting model, comparison, and the chosen model (saved to `models/model.joblib`). Running it from the top recreates every result and file; only the Gradient Boosting search (section 6.0) may pick a slightly different configuration when `final_dataset.csv` is rebuilt on another operating system (the last digit of the sine and cosine columns differs), with the same validation accuracy and the same final choice. `models/model.joblib` is the model of the saved run. |
| `predict.py` | Final predictions (see above). |
| `models/` | `model.joblib` (daily GB + NN, now the backup), `model_evening.joblib` (the final model), `city_medians.csv`, and `candidates/` (each tuned model). |
| `dataset_creation.ipynb` | Part A notebook (data understanding and preparation). |

## Key decisions of Part B
- **Split by time:** validation = 24.11.2025 to 23.11.2026 (last 12 months), training = 1.1.2010 to 23.11.2025. Hyper-parameters are tuned only on three forward-chaining yearly folds inside the training set (`time_folds`).
- **Metric:** accuracy (the metric of the final predictions), with AUC, recall, precision and F1 reported next to it.
- **Training period:** all years from 2010 (slightly better on average than from 2017 on the folds, 0.733 against 0.729).
- **Chosen model:** the average of the predicted rain probabilities of a tuned Gradient Boosting model and a tuned neural network (MLP 128-64), chosen among the models tied on mean fold accuracy (within 0.005 of the best, 0.738) by the highest fold AUC (0.798); validation accuracy 0.733, AUC 0.786. The final model is trained again on all labelled days (to 2026-11-23).
- **End-of-day features (final model only, section 7.2):** ten features of the last hours of the day from hourly data (rain, cloud, pressure, humidity, wind). With the same models and settings: mean fold accuracy 0.737 -> 0.775, validation 0.733 -> 0.766 (AUC 0.786 -> 0.837). `final_dataset.csv` holds them as its last ten columns (32 columns in all).
- **Data refresh:** all raw files were downloaded again for Part B, because Open-Meteo had re-computed `sunshine_duration` since the Part A download (precipitation and the target did not change).

---

# Part A (for reference)

> This section describes the project as submitted in Part A. The dates, row counts and fill of missing values that changed in Part B are marked; where the two differ, the Part B text above is the current one.

> For Part B, `final_dataset.csv` is rebuilt by `model_training.ipynb` (section 1.1). Re-running the Part A notebook `dataset_creation.ipynb` would overwrite it with the Part A version.

Binary classification of **RainTomorrow**: will at least 1.0 mm of precipitation fall
tomorrow, in one of 6 cities, based on today's daily weather from the
Open-Meteo Historical Weather API.

## Project structure
```
.
├── data_collection.py        # Step 1: download raw JSON from the API
├── sensing.py                # Step 2: merge local JSON -> sensed_data.csv (no API calls)
├── dataset_creation.ipynb    # Step 3: analysis, data quality, preparation, RainTomorrow
├── data/
│   ├── raw/
│   │   ├── <city>/<city>_<start>_<end>.json  # raw API responses, one folder per city
│   │   └── sensed_data.csv                    # one row per (location, date)
│   └── processed/
│       └── final_dataset.csv               # prepared data + RainTomorrow
├── requirements.txt
└── README.md
```

## Pipeline
```
Open-Meteo API -> data_collection.py -> data/raw/<city>/*.json
               -> sensing.py         -> data/raw/sensed_data.csv
               -> dataset_creation.ipynb -> data/processed/final_dataset.csv
```

## Files
| File | Role |
|---|---|
| `data_collection.py` | One GET per (location, calendar year) for the fixed range 2010-01-01 to 2026-11-24 (Part A: to 2026-11-09), saved to `data/raw/<city>/`. Saves each response byte-for-byte via a temp file, so an interrupted run never leaves a broken JSON. Skips files that already exist and are complete, so nothing is downloaded twice (a damaged file is downloaded again). Counts every request (retries included) and waits before 5,000/hour or 10,000/24h. Retries on HTTP 429, 5xx, network errors and broken responses; stops on HTTP 400 (the request must be fixed). If the API asks to wait more than 15 minutes (daily quota used up), it stops and can simply be re-run later. |
| `sensing.py` | Reads all `data/raw/<city>/*.json`, identifies the location from the coordinates inside the JSON (nearest city), adds `location` and `date`, removes duplicates by `location + date`, saves `data/raw/sensed_data.csv`. Makes no API calls. |
| `dataset_creation.ipynb` | Data understanding, prior probabilities, feature relationships, data quality checks, data preparation and creation of `RainTomorrow`. Saved with outputs and figures. |
| `requirements.txt` | Pinned package versions. |

## Data
- **Locations:** London, New York, Sydney, Berlin, Tokyo, Vancouver.
- **Period:** 2010-01-01 to 2026-11-24 (Part A: to 2026-11-09; fixed, for reproducibility). All years are kept in `final_dataset.csv`, together with the `date` column. The source model of the data changed in 2017 and in November 2024 (documented in the notebook); the training period will be chosen in Part B by validation on the most recent months.
- **Required daily variables (10):** `weather_code`, `temperature_2m_max`, `temperature_2m_min`,
  `temperature_2m_mean`, `apparent_temperature_mean`, `precipitation_sum`, `rain_sum`,
  `precipitation_hours`, `wind_speed_10m_max`, `wind_direction_10m_dominant`.
- **Extra daily variables (8):** `relative_humidity_2m_mean`, `dew_point_2m_mean`,
  `pressure_msl_mean`, `cloud_cover_mean`, `wind_gusts_10m_max`, `sunshine_duration`,
  `shortwave_radiation_sum`, `et0_fao_evapotranspiration`.
  *Test files:* the example raw file published with the assignment holds only the 10 required variables
  (and two consecutive days), so the extra variables may be missing in Part B. They are kept in the dataset;
  the notebook measures the cost of using only the 10 required variables (about 0.01-0.03 AUC).
- **Target:** within each location, sorted by date,
  `RainTomorrow = 1` if the next day's `precipitation_sum >= 1.0` mm, else `0`.
  The last day of each location is removed. No next-day information is used as a feature.
- **Final dataset** (`data/processed/final_dataset.csv`, 37,026 rows, 22 columns; Part A: 36,936 rows): `location`, `date`,
  19 features and the target. Prepared by `prepare_features` in the notebook (the same function will be
  applied to the raw test files in Part B): `weather_code` -> its rank (0-12), `wind_direction_10m_dominant`
  -> `wind_dir_sin`, `wind_dir_cos`, new `month_sin`, `month_cos`, one impossible mean temperature corrected,
  missing values filled with the median of the same city (none in the training data; Part B fills from the past only, see `features.py` above),
  and `rain_sum` and `apparent_temperature_mean` removed (near copies of `precipitation_sum` and `temperature_2m_mean`).

## How to run Part A (Python 3.11)
Run all commands from the project folder.

Windows (PowerShell):
```powershell
python -m pip install -r requirements.txt
python data_collection.py                  # downloads only missing files
python sensing.py                          # builds data/raw/sensed_data.csv
jupyter notebook dataset_creation.ipynb    # Kernel -> Restart & Run All, then save
```
macOS / Linux: the same commands with `python3`.

Close Jupyter before `pip install`, otherwise Windows may lock files.
The first full download is slow: Open-Meteo returns HTTP 429 at its rate limit,
and the script waits and continues automatically.
