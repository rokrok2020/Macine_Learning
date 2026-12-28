"""Do the HEIGHT of the clouds and the moisture of the air show rain that has not started yet? The six cities only.

    python hourly_experiment/layers.py            download 2010-01-01 to 2026-11-24, then compare on the folds

Groups, fixed before running: clouds (low / middle / high in the evening, and their change since the afternoon)
and moisture (water vapour of the whole air column and dew-point gap at 23:00, and their change since 12:00).
Rule: gain of at least 0.005 in mean fold accuracy AND a gain in every fold; if several pass, the simplest one,
unless a larger one is better by at least 0.002. The validation year is not used.
"""
import json
import sys
import time
import warnings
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
from sensing import sense_hourly

RAW = BASE / "data" / "raw_layers"
VARS = ["precipitation", "cloud_cover_low", "cloud_cover_mid", "cloud_cover_high",
        "total_column_integrated_water_vapour", "temperature_2m", "dew_point_2m"]
dc.VARIABLES["hourly"] = VARS
dc.PAUSE_BETWEEN_REQUESTS = 8           # another download may be running: stay below the per-minute limit
CLOUDS = [f"{k}_{lv}" for lv in ("low", "mid", "high") for k in ("eve", "chg")]
MOISTURE = ["vapour_23", "vapour_chg", "dew_gap_23", "dew_gap_chg"]


def features():
    h = sense_hourly(RAW).set_index(["location", "date", "hour"])
    print("hours:", len(h), "missing values:", h.isna().sum()[lambda s: s > 0].to_dict())
    h = h.groupby(level="location").ffill(limit=3)
    w = {c: h[c].unstack("hour") for c in h}
    daily = pd.read_csv(tc.SENSED_DATA, parse_dates=["date"]).set_index(["location", "date"])["precipitation_sum"]
    print("days where the 24 hours do not add up to the daily rain:", int(((w["precipitation"].sum(axis=1) - daily).abs() > 0.05).sum()), "of", len(daily))
    ev, noon, out = list(range(18, 24)), list(range(12, 18)), {}
    for lv in ("low", "mid", "high"):
        c = w[f"cloud_cover_{lv}"]
        out[f"eve_{lv}"], out[f"chg_{lv}"] = c[ev].mean(axis=1), c[ev].mean(axis=1) - c[noon].mean(axis=1)
    v, gap = w["total_column_integrated_water_vapour"], w["temperature_2m"] - w["dew_point_2m"]
    out |= {"vapour_23": v[23], "vapour_chg": v[23] - v[12], "dew_gap_23": gap[23], "dew_gap_chg": gap[23] - gap[12]}
    return pd.DataFrame(out).round(4).reset_index()


def fit(key, model, X, y, tr, te):
    warnings.filterwarnings("ignore")
    return key, clone(model).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]


def compare():
    t, _ = tc.load_split()
    n = len(t)
    t = t.merge(features(), on=["location", "date"], how="left", validate="one_to_one")
    assert len(t) == n
    print("missing after the join:", int(t[CLOUDS + MOISTURE].isna().sum().sum()))
    t[CLOUDS + MOISTURE] = t.groupby("location")[CLOUDS + MOISTURE].ffill()
    y, folds, dry = t[tc.TARGET], tc.time_folds(t), t["precipitation_sum"] < 1
    base = evening_matrix(t)
    X = {"current": base, "+ clouds": base.join(t[CLOUDS]), "+ moisture": base.join(t[MOISTURE]), "+ both": base.join(t[CLOUDS + MOISTURE])}
    gb, nn = [joblib.load(BASE / "models" / "candidates" / f"{m}.joblib") for m in ("gradient_boosting", "neural_network")]
    jobs = [((x, k, "gb"), gb, X[x], y, *folds[k]) for x in X for k in range(3)]
    jobs += [((x, k, s), clone(nn).set_params(mlp__random_state=s), X[x], y, *folds[k]) for x in X for k in range(3) for s in range(4)]
    P = dict(joblib.Parallel(n_jobs=6)(joblib.delayed(fit)(*j) for j in jobs))
    joblib.dump(P, BASE / "hourly_experiment" / "layers.pkl")
    rows, city = [], {}
    for x in X:
        parts, auc = [], []
        for k, (_, te) in enumerate(folds):
            truth, ps = y.iloc[te].to_numpy(), [(P[x, k, "gb"] + P[x, k, s]) / 2 for s in range(4)]
            auc.append(np.mean([roc_auc_score(truth, p) for p in ps]))
            parts.append(pd.DataFrame({"k": k, "location": t["location"].iloc[te].to_numpy(), "dry": dry.iloc[te].to_numpy(), "y": truth,
                                       "ok": np.mean([(p >= 0.5) == truth for p in ps], axis=0)}))
        d = pd.concat(parts)
        f = d.groupby("k")["ok"].mean()
        rows.append({"inputs": x, "fold 1": f[0], "fold 2": f[1], "fold 3": f[2], "mean": f.mean(), "AUC": np.mean(auc),
                     "missed after dry": 1 - d[d["dry"] & (d["y"] == 1)]["ok"].mean(), "missed after wet": 1 - d[~d["dry"] & (d["y"] == 1)]["ok"].mean(),
                     "false alarms": 1 - d[d["y"] == 0]["ok"].mean()})
        city[x] = d.groupby("location")["ok"].mean()
    res = pd.DataFrame(rows).set_index("inputs")
    res["gain"] = res["mean"] - res.loc["current", "mean"]
    fs = ["fold 1", "fold 2", "fold 3"]
    res["passes"] = (res["gain"] >= 0.005) & (res[fs] > res.loc["current", fs]).all(axis=1)
    res.round(4).to_csv(BASE / "hourly_experiment" / "layers_results.csv")
    print(res.round(4).T.to_string())
    print(pd.DataFrame(city).round(3).to_string())


if __name__ == "__main__":
    while True:
        try:
            dc.collect(raw_dir=RAW, kind="hourly")
            break
        except (dc.QuotaExhausted, RuntimeError) as exc:
            wait = min(getattr(exc, "wait_seconds", 900), 3600)
            print(f"{time.strftime('%H:%M')} waiting {wait / 60:.0f} min", flush=True)
            time.sleep(wait + 5)
    compare()
