"""Experiment, step 4: permutation importance of GB+NN on the test year of every fold (training set only).

Drop in accuracy when one input (or a whole group) is shuffled between days; mean of 3 folds x 10 shuffles.
Similar inputs cover for each other when shuffled alone, so the groups are the more reliable view.
"""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_folds import EVENING, inputs, load_table, tc

GROUPS = {"evening rain": ["eve_rain_18_23", "eve_rain_21_23", "eve_wet_hours"], "evening cloud": ["eve_cloud"],
          "pressure 23:00 and change": ["p_23", "dp_12_23"], "humidity 23:00": ["rh_23"],
          "wind 23:00": ["wind_23", "wind_sin_23", "wind_cos_23"], "all evening features": EVENING}


def one_fold(k, gb, nn, X, y):
    proba = lambda A: (gb.predict_proba(A)[:, 1] + nn.predict_proba(A)[:, 1]) / 2
    base, rng, out = ((proba(X) >= 0.5) == y).mean(), np.random.default_rng(k), {}
    for name, cols in {**{c: [c] for c in X.columns}, **{f"[{g}]": c for g, c in GROUPS.items()}}.items():
        drops = []
        for _ in range(10):
            A = X.copy()
            A[cols] = X[cols].to_numpy()[rng.permutation(len(X))]
            drops.append(base - ((proba(A) >= 0.5) == y).mean())
        out[name] = np.mean(drops)
    return out


if __name__ == "__main__":
    table = load_table()
    train = table[table["date"] < tc.VALIDATION_START].reset_index(drop=True)
    X, y, folds = inputs(train, True), train[tc.TARGET], tc.time_folds(train)
    m = joblib.load(Path(__file__).resolve().parent / "fold_models.pkl")
    res = joblib.Parallel(n_jobs=3)(joblib.delayed(one_fold)(k, m["GB", True, k], m["NN", True, k],
                                    X.iloc[folds[k][1]].reset_index(drop=True), y.iloc[folds[k][1]].to_numpy()) for k in range(3))
    imp = pd.DataFrame(res).T.set_axis(["fold 1", "fold 2", "fold 3"], axis=1)
    imp["mean"] = imp.mean(axis=1)
    imp = imp.sort_values("mean", ascending=False).round(4)
    imp.to_csv(Path(__file__).resolve().parent / "importance.csv")
    grouped = imp.index.str.startswith("[")
    print(imp[grouped].to_string()); print(imp[~grouped].head(14).to_string())
