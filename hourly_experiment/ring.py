"""Rain does not come only from the west: do three more points per city (east, north, south, 300 km) help?

    python hourly_experiment/ring.py

1. Downloads 162 hourly files (18 points x 9 years, 2017-01-01 to 2025-11-23) to data/raw_nearby/. If the API quota
   is used up it waits and continues; running it again downloads only missing files.
2. Compares on the tuning folds: evening features / + four western points / + all seven points.
The western points are read from west_features.csv.gz (made by nearby.py), so they are not downloaded again.

Rule, fixed before running: the three points are adopted only if they add at least 0.005 to the mean fold accuracy of
the western points AND improve every fold. The validation year is not used here.
"""
import warnings

import nearby as nb
from nearby import *

WEST_FILE = BASE / "hourly_experiment" / "west_features.csv.gz"
RING = {"E300": (300, 90), "N300": (300, 0), "S300": (300, 180)}


def main():
    nb.POINTS = RING                                        # nearby.py now downloads and reads these points
    download(dc.year_chunks(START, END)[::-1])
    ring = nb.features().rename(columns={"arriving_max": "ring_arriving_max"})
    west = pd.read_csv(WEST_FILE, parse_dates=["date"])
    west_names, ring_names = [[c for c in f if c not in ("location", "date")] for f in (west, ring)]
    t, _ = tc.load_split()
    t = t[t["date"] >= str(START)].reset_index(drop=True)
    n = len(t)
    t = t.merge(west, on=["location", "date"], validate="one_to_one").merge(ring, on=["location", "date"], validate="one_to_one")
    assert len(t) == n and not t[west_names + ring_names].isna().any().any()
    for c in west_names + ring_names:
        if c.endswith("_p"):                                # pressure relative to the city
            t[c] = t[c] - t["p_23"]
    t[west_names + ring_names] = t[west_names + ring_names].round(4)

    y, folds, dry = t[tc.TARGET], tc.time_folds(t), t["precipitation_sum"] < 1
    base = evening_matrix(t)
    X = {"evening": base, "+ west (4)": base.join(t[west_names]), "+ west and ring (7)": base.join(t[west_names + ring_names])}
    gb, nn = [joblib.load(BASE / "models" / "candidates" / f"{m}.joblib") for m in ("gradient_boosting", "neural_network")]
    jobs = [((x, k, "gb"), gb, X[x], y, *folds[k]) for x in X for k in range(3)]
    jobs += [((x, k, s), clone(nn).set_params(mlp__random_state=s), X[x], y, *folds[k]) for x in X for k in range(3) for s in range(4)]
    P = dict(joblib.Parallel(n_jobs=-2)(joblib.delayed(fit)(*j) for j in jobs))
    rows, city = [], {}
    for x in X:
        parts, auc = [], []
        for k, (_, te) in enumerate(folds):
            truth, ps = y.iloc[te].to_numpy(), [(P[x, k, "gb"] + P[x, k, s]) / 2 for s in range(4)]
            auc.append(np.mean([roc_auc_score(truth, p) for p in ps]))
            parts.append(pd.DataFrame({"k": k, "location": t["location"].iloc[te].to_numpy(), "onset": (dry.iloc[te] & (y.iloc[te] == 1)).to_numpy(),
                                       "ok": np.mean([(p >= 0.5) == truth for p in ps], axis=0)}))
        d = pd.concat(parts)
        f = d.groupby("k")["ok"].mean()
        rows.append({"inputs": x, "fold 1": f[0], "fold 2": f[1], "fold 3": f[2], "mean": f.mean(), "AUC": np.mean(auc),
                     "missed after dry": 1 - d[d["onset"]]["ok"].mean()})
        city[x] = d.groupby("location")["ok"].mean()
    res = pd.DataFrame(rows).set_index("inputs").round(4)
    res.to_csv(BASE / "hourly_experiment" / "ring_results.csv")
    print(res.to_string())
    print(pd.DataFrame(city).round(3).to_string())
    a, b = res.loc["+ west (4)"], res.loc["+ west and ring (7)"]
    ok = b["mean"] - a["mean"] >= 0.005 and all(b[f"fold {k}"] > a[f"fold {k}"] for k in (1, 2, 3))
    print(f"gain over the western points: {b['mean'] - a['mean']:+.4f} ->", "PASSES THE RULE" if ok else "does not pass the rule")


if __name__ == "__main__":
    warnings.filterwarnings("ignore")
    main()
