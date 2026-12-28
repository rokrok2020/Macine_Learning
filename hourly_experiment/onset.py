"""Rain that starts after a dry day (< 1 mm today, >= 1 mm tomorrow), with a focus on Sydney. Training set only.

1. How often it happens and how often GB+NN misses it (out-of-fold predictions, three unseen years).
2. Extra signals from the hourly data: do they still explain the errors the model makes on dry days?
3. Fold test: the signals as inputs, and more weight to the onset days (GB only).
"""
import sys, warnings
from pathlib import Path
import joblib, numpy as np, pandas as pd
from sklearn.base import clone
HERE=Path(__file__).resolve().parent; sys.path[:0]=[str(HERE.parent)]
import training_common as tc
from data_collection import RAW_HOURLY_DIR
from features import evening_matrix
from sensing import sense_hourly

def signals():
    h=sense_hourly(RAW_HOURLY_DIR).set_index(["location","date","hour"]); w={c:h[c].unstack("hour") for c in h}
    a=np.deg2rad(w["wind_direction_10m"]); e,n=w["wind_speed_10m"]*np.sin(a),w["wind_speed_10m"]*np.cos(a)
    y=lambda s:s.groupby(level="location").shift(1); p,r,c=w["pressure_msl"],w["relative_humidity_2m"],w["cloud_cover"]
    ev,af=list(range(18,24)),list(range(12,18))
    return pd.DataFrame({"pressure change, last 3 h":p[23]-p[20],"pressure change, 24 h":p[23]-y(p[23]),"humidity, evening mean":r[ev].mean(axis=1),
      "humidity change, 24 h":r[ev].mean(axis=1)-y(r[ev].mean(axis=1)),"cloud, evening minus afternoon":c[ev].mean(axis=1)-c[af].mean(axis=1),
      "wind from the east":e[23],"wind from the south":-n[23],"turn to south since 17:00":n[17]-n[23],"turn to east since 17:00":e[23]-e[17],
      "strongest evening wind":w["wind_speed_10m"][ev].max(axis=1)}).fillna(0).round(4).reset_index()
def fit(key,m,X,y,tr,te,w=None):
    warnings.filterwarnings("ignore"); kw={} if w is None else {"sample_weight":w}
    return key,clone(m).fit(X.iloc[tr],y.iloc[tr],**kw).predict_proba(X.iloc[te])[:,1]
if __name__=="__main__":
    t,_=tc.load_split(); S=signals(); names=list(S.columns[2:]); t=t.merge(S,on=["location","date"],validate="one_to_one"); y=t[tc.TARGET]; folds=tc.time_folds(t)
    s=pd.read_csv(tc.SENSED_DATA,parse_dates=["date"]).sort_values(["location","date"]); s["mm"]=s.groupby("location").precipitation_sum.shift(-1); t=t.merge(s[["location","date","mm"]],on=["location","date"])
    dry=t.precipitation_sum<1; X={"base":evening_matrix(t)}; X["signals"]=pd.concat([X["base"],t[names]],axis=1)
    gb,nn=[joblib.load(tc.MODEL_DIR/"candidates"/f"{n}.joblib") for n in("gradient_boosting","neural_network")]; J=[]
    for k,(a,b) in enumerate(folds):
        J+=[(("gb",x,k),gb,X[x],y,a,b) for x in X]+[(("nn",x,k,i),clone(nn).set_params(mlp__random_state=i),X[x],y,a,b) for x in X for i in range(4)]
        J+=[(("gb",f"w{w}",k),gb,X["base"],y,a,b,np.where(dry.iloc[a]&(y.iloc[a]==1),w,1.)) for w in(1.5,2.)]
    P=dict(joblib.Parallel(n_jobs=7)(joblib.delayed(fit)(*j) for j in J)); te=np.concatenate([f[1] for f in folds]); fo=np.repeat(range(3),[len(f[1]) for f in folds])
    def prob(g,x): return [np.concatenate([(P["gb",g,k]+P["nn",x,k,i])/2 for k in range(3)]) for i in range(4)]
    d=t.iloc[te].copy(); d["p"]=np.mean(prob("base","base"),axis=0); d["dry"]=dry.iloc[te]; d["miss"]=d.p<.5
    q=t[(t.location=="sydney")&dry]; print(f"Sydney 2010 - Nov 2025: {len(q)} dry days; followed by >=1mm {(q.mm>=1).sum()}, >=5mm {(q.mm>=5).sum()}, >=10mm {(q.mm>=10).sum()}, >=20mm {(q.mm>=20).sum()}")
    o=d[d.dry]; print("three unseen years, dry day then rain >= x: cases / missed"); 
    print(pd.DataFrame({x:[f"{len(z)} / {z.miss.sum()} ({z.miss.mean():.0%})" for lo in(1,5,10) for z in[o[(o.location==x)&(o.mm>=lo)]]] for x in sorted(o.location.unique())},index=[">=1",">=5",">=10"]).T.to_string())
    z=o[(o.location=="sydney")]; r=z[tc.TARGET]-z.p; rows=[]
    big=z[(z.mm>=5)&z.miss]; calm=z[z.mm<1]
    for n in names+["eve_cloud","p_23","dp_12_23","rh_23","wind_23","dew_point_2m_mean"]:
        cs=[np.corrcoef(r[fo[d.dry.to_numpy()][(o.location=="sydney").to_numpy()]==k],z[n][fo[d.dry.to_numpy()][(o.location=="sydney").to_numpy()]==k],)[0,1] for k in range(3)]
        ra=np.corrcoef(o[tc.TARGET]-o.p,o[n])[0,1]; rows.append([n,big[n].mean(),calm[n].mean(),np.corrcoef(r,z[n])[0,1],*cs,ra])
    print(f"\nSydney dry days: missed >=5mm n={len(big)}, stayed dry n={len(calm)}; correlation with the model's error (noise level +-{2/np.sqrt(len(z)):.2f})")
    print(pd.DataFrame(rows,columns=["signal","missed","stayed dry","corr","y1","y2","y3","all cities"]).round(2).to_string(index=False)); syd=(d.location=="sydney").to_numpy(); Y=d[tc.TARGET].to_numpy(); D=d.dry.to_numpy()
    print("\nfold test"); 
    for lab,g,x in(("current","base","base"),("+ 10 signals","signals","signals"),("onset weight 1.5","w1.5","base"),("onset weight 2","w2.0","base")):
        H=[(p>=.5)==Y for p in prob(g,x)]; A=[np.mean([h[fo==k].mean() for h in H]) for k in range(3)]
        print(f"{lab:18s}",*[f"{v:.4f}" for v in A],f"mean {np.mean(A):.4f} | Sydney {np.mean([h[syd].mean() for h in H]):.4f} | onset missed {1-np.mean([h[D&(Y==1)].mean() for h in H]):.3f}")
