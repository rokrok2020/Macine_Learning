"""Pilot: does the weather WEST of each city (where most systems come from at these latitudes) show rain that is
about to arrive, when the wind there blows towards the city? Four points per city, hourly, 2017-01-01 to 2025-11-23 (training period only).

    python hourly_experiment/nearby.py            download, then compare on the folds
    python hourly_experiment/nearby.py --rest     download the other years (2010-2016, 2025-11-24 to 2026-11-24), then
                                                  compare on the same folds with training from 2010

Fixed before running: the points, the features, and the rule (gain of at least 0.005 and a gain in every fold).
Both arms train from 2017, with the same folds, settings and seeds. Times are the local time of the CITY.
"""
import json
import math
import sys
import time
import warnings
from datetime import date
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import requests
from sklearn.base import clone
from sklearn.metrics import roc_auc_score

BASE = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(BASE))
import data_collection as dc
import training_common as tc
from features import evening_matrix

RAW, START, END = BASE / "data" / "raw_nearby", date(2017, 1, 1), date(2025, 11, 23)
POINTS = {"W300": (300, 270), "W800": (800, 270), "NW500": (500, 315), "SW500": (500, 225)}      # km, compass bearing
ZONES = {"london": "Europe/London", "new_york": "America/New_York", "sydney": "Australia/Sydney",
         "berlin": "Europe/Berlin", "tokyo": "Asia/Tokyo", "vancouver": "America/Vancouver"}
VARS = ["precipitation", "cloud_cover", "pressure_msl", "relative_humidity_2m", "wind_speed_100m", "wind_direction_100m"]
dc.VARIABLES["hourly"] = VARS


def move(lat, lon, km, bearing):
    a, b, d, t = math.radians(lat), math.radians(lon), km / 6371, math.radians(bearing)
    lat2 = math.asin(math.sin(a) * math.cos(d) + math.cos(a) * math.sin(d) * math.cos(t))
    lon2 = b + math.atan2(math.sin(t) * math.sin(d) * math.cos(a), math.cos(d) - math.sin(a) * math.sin(lat2))
    return round(math.degrees(lat2), 4), round((math.degrees(lon2) + 540) % 360 - 180, 4)


def towards_city(city, name, speed, direction):
    """Wind speed in the direction point -> city (km/h, negative = away). Wind direction is where it comes FROM."""
    lat, lon = dc.LOCATIONS[city]
    la, lo = move(lat, lon, *POINTS[name])
    a, b, d = math.radians(la), math.radians(lat), math.radians(lon - lo)
    bearing = math.atan2(math.sin(d) * math.cos(b), math.cos(a) * math.sin(b) - math.sin(a) * math.cos(b) * math.cos(d))
    return speed * np.cos(np.deg2rad(direction + 180) - bearing)


def download(chunks):
    limiter = dc.RateLimiter()
    with requests.Session() as session:
        for start, end in chunks:
            for city, (lat, lon) in dc.LOCATIONS.items():
                for name in POINTS:
                    folder = RAW / city / name
                    folder.mkdir(parents=True, exist_ok=True)
                    out = folder / f"{city}_{name}_{start}_{end}.json"
                    if dc.already_downloaded(out, "hourly"):
                        continue
                    la, lo = move(lat, lon, *POINTS[name])
                    params = {"latitude": la, "longitude": lo, "start_date": start.isoformat(), "end_date": end.isoformat(),
                              "hourly": ",".join(VARS), "timezone": ZONES[city]}
                    while True:
                        try:
                            content = dc.fetch(session, limiter, params)
                            break
                        except (dc.QuotaExhausted, RuntimeError) as exc:
                            wait = min(getattr(exc, "wait_seconds", 900), 3600)
                            print(f"{time.strftime('%H:%M')} waiting {wait / 60:.0f} min ({exc})", flush=True)
                            time.sleep(wait + 5)
                    tmp = out.with_suffix(".part")
                    tmp.write_bytes(content)
                    tmp.replace(out)
                    time.sleep(dc.PAUSE_BETWEEN_REQUESTS)
            print(f"{time.strftime('%H:%M')} {start} to {end} ready", flush=True)


def features():
    """Per city and day: rain, cloud, pressure and humidity at the four points in the last hours of the day."""
    parts = []
    for city in dc.LOCATIONS:
        offset = json.loads(next((BASE / "data" / "raw_hourly" / city).glob("*2020*.json")).read_text(encoding="utf-8"))["utc_offset_seconds"]
        cols = {}
        for name in POINTS:
            js = [json.loads(p.read_text(encoding="utf-8")) for p in sorted((RAW / city / name).glob("*.json"))]
            assert all(j["utc_offset_seconds"] == offset for j in js), (city, name)       # same clock as the city: no shifted hours
            h = pd.concat([pd.DataFrame(j["hourly"]) for j in js])
            ts = pd.to_datetime(h["time"])
            w = {v: pd.Series(h[v].to_numpy(float), index=[ts.dt.normalize(), ts.dt.hour]).unstack() for v in VARS}
            ev = list(range(18, 24))
            cols |= {f"{name}_rain6": w["precipitation"][ev].sum(axis=1), f"{name}_rain2": w["precipitation"][[22, 23]].sum(axis=1),
                     f"{name}_cloud": w["cloud_cover"][ev].mean(axis=1), f"{name}_p": w["pressure_msl"][23],
                     f"{name}_dp": w["pressure_msl"][23] - w["pressure_msl"][12], f"{name}_rh": w["relative_humidity_2m"][23]}
            wind = towards_city(city, name, w["wind_speed_100m"][ev], w["wind_direction_100m"][ev]).mean(axis=1)
            cols |= {f"{name}_wind_to_city": wind, f"{name}_arriving": cols[f"{name}_rain6"] * wind.clip(lower=0) / 10}
        cols["arriving_max"] = pd.concat([cols[f"{p}_arriving"] for p in POINTS], axis=1).max(axis=1)
        parts.append(pd.DataFrame(cols).rename_axis("date").reset_index().assign(location=city))
    return pd.concat(parts, ignore_index=True)


def fit(key, model, X, y, tr, te):
    warnings.filterwarnings("ignore")
    return key, clone(model).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]


def compare(first=START, output="nearby_results.csv"):
    t, _ = tc.load_split()
    t = t[t["date"] >= str(first)].reset_index(drop=True)
    n, near = len(t), features()
    t = t.merge(near, on=["location", "date"], how="left", validate="one_to_one")
    names = [c for c in near if c not in ("location", "date")]
    assert len(t) == n
    print("missing values in the nearby data:", int(t[names].isna().sum().sum()))
    for p in POINTS:                                       # pressure relative to the city: is the low out there?
        t[f"{p}_p"] = t[f"{p}_p"] - t["p_23"]
    t[names] = t.groupby("location")[names].ffill().fillna(0).round(4)
    y, folds, dry = t[tc.TARGET], tc.time_folds(t), t["precipitation_sum"] < 1
    X = {"without": evening_matrix(t)}
    wind = [c for c in names if "wind_to_city" in c or "arriving" in c]
    X["points"] = pd.concat([X["without"], t[[c for c in names if c not in wind]]], axis=1)
    X["points + wind"] = pd.concat([X["points"], t[wind]], axis=1)
    dry_days = t[dry]
    print("dry day here, rain at a point AND wind towards the city (arriving_max >= 5): "
          f"rain tomorrow {t[dry & (t['arriving_max'] >= 5)][tc.TARGET].mean():.0%}, all dry days {dry_days[tc.TARGET].mean():.0%}")
    gb, nn = [joblib.load(BASE / "models" / "candidates" / f"{m}.joblib") for m in ("gradient_boosting", "neural_network")]
    jobs = [((x, k, "gb"), gb, X[x], y, *folds[k]) for x in X for k in range(3)]
    jobs += [((x, k, s), clone(nn).set_params(mlp__random_state=s), X[x], y, *folds[k]) for x in X for k in range(3) for s in range(4)]
    P = dict(joblib.Parallel(n_jobs=7)(joblib.delayed(fit)(*j) for j in jobs))
    rows, city = [], {}
    for x in X:
        r, hits = {"nearby points": x}, []
        for k, (_, te) in enumerate(folds):
            truth = y.iloc[te].to_numpy()
            ps = [(P[x, k, "gb"] + P[x, k, s]) / 2 for s in range(4)]
            r[f"fold {k + 1}"] = np.mean([((p >= 0.5) == truth).mean() for p in ps])
            r[f"AUC {k + 1}"] = np.mean([roc_auc_score(truth, p) for p in ps])
            r[f"GB {k + 1}"], r[f"NN {k + 1}"] = ((P[x, k, "gb"] >= 0.5) == truth).mean(), np.mean([((P[x, k, s] >= 0.5) == truth).mean() for s in range(4)])
            hits.append(pd.DataFrame({"location": t["location"].iloc[te].to_numpy(), "onset": (dry.iloc[te] & (y.iloc[te] == 1)).to_numpy(),
                                      "ok": np.mean([(p >= 0.5) == truth for p in ps], axis=0)}))
        for m in ("fold", "AUC", "GB", "NN"):
            r[f"mean {m}"] = np.mean([r[f"{m} {k}"] for k in (1, 2, 3)])
        h = pd.concat(hits)
        r["onset missed"] = 1 - h[h["onset"]]["ok"].mean()
        city[x] = h.groupby("location")["ok"].mean()
        rows.append(r)
    res = pd.DataFrame(rows).set_index("nearby points").T
    res["gain"] = res["points + wind"] - res["without"]          # the rule is applied to this arm
    res.round(4).to_csv(BASE / "hourly_experiment" / output)
    print(res.round(4).to_string())
    print(pd.DataFrame(city).round(3).to_string())
    ok = res.loc["mean fold", "gain"] >= 0.005 and all(res.loc[f"fold {k}", "gain"] > 0 for k in (1, 2, 3))
    print("PASSES THE RULE" if ok else "does not pass the rule")


if __name__ == "__main__":
    if "--rest" in sys.argv:
        download(dc.year_chunks(date(2025, 11, 24), dc.END_DATE)[::-1] + dc.year_chunks(dc.START_DATE, date(2016, 12, 31))[::-1])
        days = features().groupby("location")["date"].agg(["min", "max", "size", "nunique"])
        print(days.to_string())
        assert (days["size"] == days["nunique"]).all() and (days["size"] == (dc.END_DATE - dc.START_DATE).days + 1).all()
        compare(dc.START_DATE, "nearby_results_from_2010.csv")
    else:
        download(dc.year_chunks(START, END)[::-1])            # newest years first
        compare()
