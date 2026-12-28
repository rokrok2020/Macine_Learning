"""Experiment, step 5: the validation year (2025-11-24 to 2026-11-23), run ONCE after the folds showed a gain
of more than 2 points. Nothing (features, hyper-parameters, threshold) was chosen from this output."""
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, confusion_matrix, precision_score, recall_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_folds import CANDIDATES, fit_fold, inputs, load_table, tc

if __name__ == "__main__":
    table = load_table()
    y, is_valid = table[tc.TARGET], table["date"] >= tc.VALIDATION_START
    tr, te = np.flatnonzero(~is_valid), np.flatnonzero(is_valid)
    X = {e: inputs(table, e) for e in (False, True)}
    models = dict(joblib.Parallel(n_jobs=4)(joblib.delayed(fit_fold)(n, e, "v", X[e], y, tr, te) for n in CANDIDATES for e in X))
    truth, rows, ok = y.iloc[te].to_numpy(), [], {}
    for e in X:
        P = {n: models[n, e, "v"].predict_proba(X[e])[:, 1] for n in CANDIDATES}
        P["GB+NN"] = (P["GB"] + P["NN"]) / 2
        for n, p in P.items():
            hat = (p[te] >= 0.5).astype(int)
            rows.append({"model": n, "evening": "with" if e else "without", "train acc": accuracy_score(y.iloc[tr], p[tr] >= 0.5),
                         "valid acc": accuracy_score(truth, hat), "valid AUC": roc_auc_score(truth, p[te]),
                         "recall": recall_score(truth, hat), "precision": precision_score(truth, hat)})
            if n == "GB+NN":
                ok[e] = hat == truth
                print(f"GB+NN, evening={e}: confusion matrix (rows = truth 0/1)\n{confusion_matrix(truth, hat)}")
    result = pd.DataFrame(rows).sort_values(["model", "evening"], ascending=[True, False]).set_index(["model", "evening"]).round(4)
    result.to_csv(Path(__file__).resolve().parent / "validation_results.csv")
    print(result.to_string())
    valid = table.iloc[te]
    print(pd.DataFrame({"without": ok[False], "with": ok[True]}).groupby(valid["location"].to_numpy()).mean().round(3).to_string())
    gain = pd.Series(ok[True].astype(int) - ok[False]).groupby((valid["date"] - valid["date"].min()).dt.days.to_numpy() // 14).agg(["sum", "size"]).to_numpy()
    i = np.random.default_rng(0).integers(0, len(gain), (5000, len(gain)))
    boot = gain[i, 0].sum(1) / gain[i, 1].sum(1)
    print("gain", round(gain[:, 0].sum() / len(te), 4), "95% interval (two-week blocks)", np.quantile(boot, [.025, .975]).round(4))
