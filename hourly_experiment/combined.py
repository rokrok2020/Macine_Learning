"""Do cloud layers still add anything on top of the nearby points? Training from 2017, tuning folds only.
Same rule as before: at least 0.005 and a gain in every fold, compared with the nearby points alone.
Moisture is left out: it did not pass alone and the water vapour is missing on about 1,100 city-days."""
import nearby as nb                     # first: layers.py also sets the list of hourly variables, only used for downloads
import layers as ly
from nearby import *

if __name__ == "__main__":
    t, _ = tc.load_split()
    t = t[t["date"] >= str(START)].reset_index(drop=True)
    near = nb.features()
    names = [c for c in near if c not in ("location", "date")]
    t = t.merge(near, on=["location", "date"], validate="one_to_one").merge(ly.features(), on=["location", "date"], validate="one_to_one")
    for p in POINTS:
        t[f"{p}_p"] = t[f"{p}_p"] - t["p_23"]
    assert not t[names + ly.CLOUDS].isna().any().any()
    t[names] = t[names].round(4)
    y, folds, dry = t[tc.TARGET], tc.time_folds(t), t["precipitation_sum"] < 1
    base = evening_matrix(t)
    X = {"evening": base, "points+wind": base.join(t[names]), "clouds": base.join(t[ly.CLOUDS]),
         "points+wind+clouds": base.join(t[names + ly.CLOUDS])}
    gb, nn = [joblib.load(BASE / "models" / "candidates" / f"{m}.joblib") for m in ("gradient_boosting", "neural_network")]
    P = dict(joblib.Parallel(n_jobs=7)([joblib.delayed(fit)((x, k, "gb"), gb, X[x], y, *folds[k]) for x in X for k in range(3)] +
             [joblib.delayed(fit)((x, k, s), clone(nn).set_params(mlp__random_state=s), X[x], y, *folds[k]) for x in X for k in range(3) for s in range(4)]))
    rows = []
    for x in X:
        a, u, miss = [], [], []
        for k, (_, te) in enumerate(folds):
            truth, ps = y.iloc[te].to_numpy(), [(P[x, k, "gb"] + P[x, k, s]) / 2 for s in range(4)]
            on = (dry.iloc[te] & (y.iloc[te] == 1)).to_numpy()
            a.append(np.mean([((p >= 0.5) == truth).mean() for p in ps]))
            u.append(np.mean([roc_auc_score(truth, p) for p in ps]))
            miss.append(np.mean([(p[on] < 0.5).mean() for p in ps]))
        rows.append([x, X[x].shape[1], *a, np.mean(a), np.mean(u), np.mean(miss)])
    res = pd.DataFrame(rows, columns=["inputs", "number", "fold 1", "fold 2", "fold 3", "mean", "AUC", "missed after dry"]).round(4)
    res.to_csv(BASE / "hourly_experiment" / "combined_results.csv", index=False)
    print(res.to_string(index=False))
