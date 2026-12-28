"""Experiment, step 7: the last round, on the tuning folds only (old hyper-parameters, 35 inputs as the base).

A. average of 8 neural networks (seeds 0-7) instead of one
B. six changes since the days before (pressure, cloud, humidity, dew point, temperature)
C. more weight to recent years, half-life 8 years (GB only: sklearn's MLP takes no row weights)
D. all three
Rule fixed before running: adopt only with a gain of at least 0.005 AND a gain in every fold; if several
pass, the simplest one, unless a more complex one is better by at least 0.002.
Rows with one network show the average result over the 8 seeds, so that no seed wins by luck.
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_folds import BASE_DIR, inputs, load_table, tc

SEEDS, HALF_LIFE = range(8), 8
CHANGED = ["pressure_msl_mean", "cloud_cover_mean", "relative_humidity_2m_mean", "dew_point_2m_mean", "temperature_2m_mean"]


def changes(table):
    """Change since yesterday (and pressure since 3 days ago) in the same city: earlier days only."""
    d = table.sort_values(["location", "date"])
    g = d.groupby("location")
    assert g["date"].diff().dropna().dt.days.eq(1).all()
    out = pd.DataFrame({f"d1_{c}": g[c].diff() for c in CHANGED})
    out["d3_pressure"] = g["pressure_msl_mean"].diff(3)
    return out.fillna(0).loc[table.index]                  # empty only on the first days of 2010


def fit(key, model, X, y, tr, te, weight=None):
    warnings.filterwarnings("ignore")
    extra = {} if weight is None else {"sample_weight": weight}
    return key, clone(model).fit(X.iloc[tr], y.iloc[tr], **extra).predict_proba(X.iloc[te])[:, 1]


if __name__ == "__main__":
    table = load_table()
    train = table[table["date"] < tc.VALIDATION_START].reset_index(drop=True)
    y, folds = train[tc.TARGET], tc.time_folds(train)
    X = {"base": inputs(train, True)}
    X["changes"] = pd.concat([X["base"], changes(train)], axis=1)
    gb, nn = [joblib.load(BASE_DIR / "models" / "candidates" / f"{n}.joblib") for n in ("gradient_boosting", "neural_network")]
    jobs = []
    for s in X:
        for k, (tr, te) in enumerate(folds):
            age = (train["date"].iloc[tr].max() - train["date"].iloc[tr]).dt.days.to_numpy() / 365.25
            jobs += [((s, k, "gb", False), gb, X[s], y, tr, te), ((s, k, "gb", True), gb, X[s], y, tr, te, 0.5 ** (age / HALF_LIFE))]
            jobs += [((s, k, "nn", i), clone(nn).set_params(mlp__random_state=i), X[s], y, tr, te) for i in SEEDS]
    P = dict(joblib.Parallel(n_jobs=7)(joblib.delayed(fit)(*j) for j in jobs))

    rows = []
    for name, s, recent, average in [("base: GB + 1 network", "base", False, False), ("A: 8 networks", "base", False, True),
                                     ("B: changes", "changes", False, False), ("C: recent years", "base", True, False),
                                     ("A+B", "changes", False, True), ("D: all three", "changes", True, True)]:
        acc, auc = [], []
        for k, (_, te) in enumerate(folds):
            nets = [P[s, k, "nn", i] for i in SEEDS]
            ps = [(P[s, k, "gb", recent] + n) / 2 for n in ([np.mean(nets, axis=0)] if average else nets)]
            acc.append(np.mean([accuracy_score(y.iloc[te], p >= 0.5) for p in ps]))
            auc.append(np.mean([roc_auc_score(y.iloc[te], p) for p in ps]))
        rows.append({"model": name, "fold 1": acc[0], "fold 2": acc[1], "fold 3": acc[2], "accuracy": np.mean(acc), "AUC": np.mean(auc)})
    res = pd.DataFrame(rows)
    f = ["fold 1", "fold 2", "fold 3"]
    res["gain"] = res["accuracy"] - res["accuracy"][0]
    res["passes"] = (res["gain"] >= 0.005) & (res[f] > res[f].iloc[0]).all(axis=1)
    res.round(4).to_csv(HERE / "last_round.csv", index=False)
    print(res.round(4).to_string(index=False))
