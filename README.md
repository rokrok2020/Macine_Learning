Group: 61

# Machine Learning 364-1-1811 - Project Part B (built on Part A)

**Python 3.11.** Run command for the final predictions:
```
python predict.py --start YYYY-MM-DD --end YYYY-MM-DD --out predictions.csv
```

## Part B files (work in progress, branch `part-b`)
| File | Role |
|---|---|
| `features.py` | Data preparation as one function, `make_features` (same steps as Part A's `prepare_features`; missing values now filled from the past only: last known value of the city, then the training-set median of the city). Used by the notebook and by `predict.py`. |
| `training_common.py` | Shared settings of every model: time split (validation = 24.11.2025-23.11.2026), tuning folds inside the training set, metric (accuracy), evaluation and baselines. |
| `model_training.ipynb` | Section 1: rebuilds `final_dataset.csv`, the split, the folds, the metric and the training period. Model sections follow. |
| `predict.py` | Downloads the test range into `test/`, runs sensing -> features -> saved model, writes `id,prediction`. |
| `models/` | `city_medians.csv` (training-set medians for missing values); the trained model will be saved here. |

Data now ends on **2026-11-24** (the last day allowed), and all raw files were downloaded again because Open-Meteo re-computed `sunshine_duration` for every year since the Part A download.

---

# Part A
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
| `data_collection.py` | One GET per (location, calendar year) for the fixed range 2010-01-01 to 2026-11-09, saved to `data/raw/<city>/`. Saves each response byte-for-byte via a temp file, so an interrupted run never leaves a broken JSON. Skips files that already exist and are complete, so nothing is downloaded twice (a damaged file is downloaded again). Counts every request (retries included) and waits before 5,000/hour or 10,000/24h. Retries on HTTP 429, 5xx, network errors and broken responses; stops on HTTP 400 (the request must be fixed). If the API asks to wait more than 15 minutes (daily quota used up), it stops and can simply be re-run later. |
| `sensing.py` | Reads all `data/raw/<city>/*.json`, identifies the location from the coordinates inside the JSON (nearest city), adds `location` and `date`, removes duplicates by `location + date`, saves `data/raw/sensed_data.csv`. Makes no API calls. |
| `dataset_creation.ipynb` | Data understanding, prior probabilities, feature relationships, data quality checks, data preparation and creation of `RainTomorrow`. Saved with outputs and figures. |
| `requirements.txt` | Pinned package versions. |

## Data
- **Locations:** London, New York, Sydney, Berlin, Tokyo, Vancouver.
- **Period:** 2010-01-01 to 2026-11-09 (fixed, for reproducibility). All years are kept in `final_dataset.csv`, together with the `date` column. The source model of the data changed in 2017 and in November 2024 (documented in the notebook); the training period will be chosen in Part B by validation on the most recent months.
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
- **Final dataset** (`data/processed/final_dataset.csv`, 36,936 rows, 22 columns): `location`, `date`,
  19 features and the target. Prepared by `prepare_features` in the notebook (the same function will be
  applied to the raw test files in Part B): `weather_code` -> its rank (0-12), `wind_direction_10m_dominant`
  -> `wind_dir_sin`, `wind_dir_cos`, new `month_sin`, `month_cos`, one impossible mean temperature corrected,
  missing values filled with the training median of the same city (none in the training data),
  and `rain_sum` and `apparent_temperature_mean` removed (near copies of `precipitation_sum` and `temperature_2m_mean`).

## How to run (Python 3.10-3.13)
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
