"""Experiment, step 3: the same models with and without the end-of-day features, on the tuning folds only.

Models: our tuned Gradient Boosting and neural network (hyper-parameters read from models/candidates/,
trained again on every fold) and their average, as in the final model. Same folds, same seeds.
The validation year is not used here.
"""
import sys
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score

BASE_DIR = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(BASE_DIR), str(BASE_DIR / "hourly_experiment")]
import training_common as tc
from evening_features import EVENING

CANDIDATES = {"GB": "gradient_boosting", "NN": "neural_network"}


def load_table() -> pd.DataFrame:
    """final_dataset.csv + the evening features, joined on (location, date)."""
    final = tc.load_final()
    evening = pd.read_csv(BASE_DIR / "hourly_experiment" / "evening_features.csv", parse_dates=["date"])
    table = final.merge(evening, on=["location", "date"], how="left", validate="one_to_one")
    assert len(table) == len(final) and not table.duplicated(["location", "date"]).any()
    assert not table[EVENING].isna().any().any()
    return table.sort_values(["date", "location"]).reset_index(drop=True)


def inputs(table: pd.DataFrame, evening: bool) -> pd.DataFrame:
    X = tc.xy(table)[0]
    return pd.concat([X, table[EVENING]], axis=1) if evening else X


def fit_fold(name, evening, k, X, y, tr, te):
    warnings.filterwarnings("ignore")
    model = clone(joblib.load(BASE_DIR / "models" / "candidates" / f"{CANDIDATES[name]}.joblib")).fit(X.iloc[tr], y.iloc[tr])
    return (name, evening, k), model


if __name__ == "__main__":
    table = load_table()
    train = table[table["date"] < tc.VALIDATION_START].reset_index(drop=True)
    y, folds = train[tc.TARGET], tc.time_folds(train)
    X = {e: inputs(train, e) for e in (False, True)}
    print(f"training rows: {len(train):,}; inputs: {X[False].shape[1]} without, {X[True].shape[1]} with")
    models = dict(joblib.Parallel(n_jobs=6)(joblib.delayed(fit_fold)(n, e, k, X[e], y, *folds[k])
                                            for n in CANDIDATES for e in X for k in range(3)))
    joblib.dump(models, BASE_DIR / "hourly_experiment" / "fold_models.pkl")

    rows = []
    for e in X:
        proba = {n: [models[n, e, k].predict_proba(X[e].iloc[folds[k][1]])[:, 1] for k in range(3)] for n in CANDIDATES}
        proba["GB+NN"] = [(a + b) / 2 for a, b in zip(proba["GB"], proba["NN"])]
        for n, ps in proba.items():
            truth = [y.iloc[f[1]] for f in folds]
            acc = [accuracy_score(t, p >= 0.5) for t, p in zip(truth, ps)]
            auc = [roc_auc_score(t, p) for t, p in zip(truth, ps)]
            rows.append({"model": n, "evening": "with" if e else "without", **{f"acc {k+1}": acc[k] for k in range(3)},
                         "acc mean": np.mean(acc), **{f"AUC {k+1}": auc[k] for k in range(3)}, "AUC mean": np.mean(auc)})
    result = pd.DataFrame(rows).sort_values(["model", "evening"], ascending=[True, False]).set_index(["model", "evening"])
    result.round(4).to_csv(BASE_DIR / "hourly_experiment" / "fold_results.csv")
    print(result.round(4).to_string())
