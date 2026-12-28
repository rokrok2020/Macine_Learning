"""Experiment, step 6: tune GB and the network again, now with the end-of-day features (35 inputs).

Same method, ranges, folds and metric as model_training.ipynb (sections 3.3 and 6.0); training set only.
Rule fixed before running: keep the old settings unless GB+NN gains at least 0.002 in mean fold accuracy,
old and new both averaged over 5 random seeds of the network (one seed can win by luck).
"""
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint
from sklearn.base import clone
from sklearn.metrics import accuracy_score, roc_auc_score
from sklearn.model_selection import ParameterGrid, ParameterSampler

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from run_folds import BASE_DIR, inputs, load_table, tc

SEEDS, START = range(5), time.time()


def fold_proba(model, params, k, X, y, tr, te):
    warnings.filterwarnings("ignore")
    return clone(model).set_params(**params).fit(X.iloc[tr], y.iloc[tr]).predict_proba(X.iloc[te])[:, 1]


def run(model, configs):
    """Fold probabilities of every configuration: a list of [fold 1, fold 2, fold 3]."""
    flat = pool(joblib.delayed(fold_proba)(model, c, k, X, y, *folds[k]) for c in configs for k in range(3))
    return [flat[i:i + 3] for i in range(0, len(flat), 3)]


def acc(ps):
    return np.array([accuracy_score(t, p >= 0.5) for t, p in zip(truth, ps)])


def ranked(configs, probas, name):
    table = pd.DataFrame(configs).astype(str).assign(CV=[acc(p).mean() for p in probas]).sort_values("CV", ascending=False)
    table.round(4).to_csv(HERE / f"retune_{name}.csv", index=False)
    print(f"\n[{time.time() - START:.0f} s] {name}: {len(configs)} configurations\n{table.head(5).round(4).to_string(index=False)}", flush=True)
    return [configs[i] for i in table.index]


if __name__ == "__main__":
    table = load_table()
    train = table[table["date"] < tc.VALIDATION_START].reset_index(drop=True)
    X, y, folds = inputs(train, True), train[tc.TARGET], tc.time_folds(train)
    truth = [y.iloc[f[1]].to_numpy() for f in folds]
    old_gb, old_nn = [joblib.load(BASE_DIR / "models" / "candidates" / f"{n}.joblib") for n in ("gradient_boosting", "neural_network")]
    with joblib.Parallel(n_jobs=7) as pool:
        space = {"learning_rate": loguniform(0.01, 0.2), "max_iter": randint(100, 600), "max_leaf_nodes": randint(8, 64),
                 "min_samples_leaf": randint(20, 300), "l2_regularization": loguniform(1e-3, 10)}
        gb_configs = list(ParameterSampler(space, 40, random_state=tc.RANDOM_STATE))
        best_gb = ranked(gb_configs, run(old_gb, gb_configs), "gb")[0]

        default = {"mlp__learning_rate_init": 1e-3, "mlp__batch_size": 200}
        grid_1 = [{**default, **c} for c in ParameterGrid({
            "mlp__hidden_layer_sizes": [(16,), (32,), (64,), (128,), (32, 16), (64, 32), (128, 64), (64, 64, 32)],
            "mlp__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0], "mlp__activation": ["relu", "tanh"]})]
        top_1 = ranked(grid_1, run(old_nn, grid_1), "nn_architecture")
        grid_2 = [{**top_1[0], **c} for c in ParameterGrid({"mlp__learning_rate_init": [1e-4, 3e-4, 1e-3, 3e-3, 1e-2],
                                                            "mlp__batch_size": [32, 64, 200, 512]})]
        top_2 = ranked(grid_2, run(old_nn, grid_2), "nn_learning")

        finalists = [{}]                                          # {} = the old settings
        for c in top_1[:4] + top_2[:2]:
            if c not in finalists:
                finalists.append(c)
        seeded = run(old_nn, [{**c, "mlp__random_state": s} for c in finalists for s in SEEDS])
        nn = [seeded[i:i + 5] for i in range(0, len(seeded), 5)]
        seed_table = pd.DataFrame([{"config": str(c or "old settings"), "mean of 5 seeds": np.mean([acc(p).mean() for p in ps]),
                                    "std": np.std([acc(p).mean() for p in ps])} for c, ps in zip(finalists, nn)])
        seed_table.round(4).to_csv(HERE / "retune_nn_seeds.csv", index=False)
        print(f"\n[{time.time() - START:.0f} s]\n{seed_table.round(4).to_string()}", flush=True)
        gb_old, gb_new = run(old_gb, [{}, best_gb])

    best = 1 + int(seed_table["mean of 5 seeds"][1:].argmax())
    rows = []
    for name, g, n in [("old settings", gb_old, nn[0]), ("new GB, old NN", gb_new, nn[0]),
                       ("old GB, new NN", gb_old, nn[best]), ("both new", gb_new, nn[best])]:
        both = [[(a + b) / 2 for a, b in zip(g, p)] for p in n]
        a = np.mean([acc(p) for p in both], axis=0)
        auc = np.mean([[roc_auc_score(t, q) for t, q in zip(truth, p)] for p in both])
        rows.append({"GB+NN": name, "GB alone": acc(g).mean(), "NN alone": np.mean([acc(p).mean() for p in n]),
                     "fold 1": a[0], "fold 2": a[1], "fold 3": a[2], "accuracy": a.mean(), "AUC": auc})
    final = pd.DataFrame(rows).round(4)
    final.to_csv(HERE / "retune_final.csv", index=False)
    print(f"\n[{time.time() - START:.0f} s] best GB: {best_gb}\nbest NN: {finalists[best]}\n{final.to_string(index=False)}")
