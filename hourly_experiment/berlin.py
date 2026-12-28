"""Why rain is missed more often in Berlin: out-of-fold predictions of GB+NN on three unseen years. Training set only."""
from onset import *
from sklearn.metrics import roc_auc_score
if __name__=="__main__":
    t,_=tc.load_split(); S=signals(); names=list(S.columns[2:]); t=t.merge(S,on=["location","date"],validate="one_to_one"); y=t[tc.TARGET]; folds=tc.time_folds(t)
    s=pd.read_csv(tc.SENSED_DATA,parse_dates=["date"]).sort_values(["location","date"]); s["mm"]=s.groupby("location").precipitation_sum.shift(-1); t=t.merge(s[["location","date","mm"]],on=["location","date"])
    gb,nn=[joblib.load(tc.MODEL_DIR/"candidates"/f"{n}.joblib") for n in("gradient_boosting","neural_network")]; X=evening_matrix(t)
    P=dict(joblib.Parallel(n_jobs=6)(joblib.delayed(fit)((m,k),e,X,y,a,b) for k,(a,b) in enumerate(folds) for m,e in(("g",gb),("n",nn))))
    d=pd.concat([t.iloc[b].assign(p=(P["g",k]+P["n",k])/2,k=k) for k,(_,b) in enumerate(folds)]); d["R"]=d[tc.TARGET]; d["wet"]=d.precipitation_sum>=1; d["miss"]=d.p<.5
    r=d[d.R==1]; G=lambda f:d.groupby("location").apply(f,include_groups=False)
    print("three unseen years"); print(pd.DataFrame({"accuracy":G(lambda g:((g.p>=.5)==g.R).mean()),"AUC":G(lambda g:roc_auc_score(g.R,g.p)),"rain days":G(lambda g:g.R.mean()),"mean probability":G(lambda g:g.p.mean()),"predicted rain":G(lambda g:(g.p>=.5).mean()),
      "missed":r.groupby("location").miss.mean(),"false alarms":G(lambda g:((g.p>=.5)&(g.R==0)).sum()),"P(rain|wet today)":G(lambda g:g[g.wet].R.mean()),"rain 1-3mm share":r.groupby("location").mm.apply(lambda m:(m<3).mean()),"median mm":r.groupby("location").mm.median()}).round(2).T.to_string())
    print("\nmissed by year"); print(r.pivot_table(index="location",columns="k",values="miss").round(2).to_string())
    print("\nmissed: rain after dry / wet day"); print(r.pivot_table(index="location",columns="wet",values="miss").round(2).to_string())
    se={12:"Dec-Feb",1:"Dec-Feb",2:"Dec-Feb",3:"Mar-May",4:"Mar-May",5:"Mar-May",6:"Jun-Aug",7:"Jun-Aug",8:"Jun-Aug",9:"Sep-Nov",10:"Sep-Nov",11:"Sep-Nov"}; r=r.assign(season=r.date.dt.month.map(se))
    print("\nBerlin missed by season"); print(r[r.location=="berlin"].groupby("season").miss.agg(["size","mean"]).round(2).T.to_string())
    b=d[d.location=="berlin"]; print("\nBerlin probability given on missed days",pd.cut(b[(b.R==1)&b.miss].p,[0,.2,.3,.4,.5]).value_counts(sort=False,normalize=True).round(2).to_dict())
    e=[(n,np.corrcoef(b.R-b.p,b[n])[0,1],*[np.corrcoef((b.R-b.p)[b.k==k],b[n][b.k==k])[0,1] for k in range(3)]) for n in names]; print("\nsignals vs the model's error in Berlin (noise +-%.2f)"%(2/np.sqrt(len(b)))); print(pd.DataFrame(e,columns=["signal","corr","y1","y2","y3"]).round(2).to_string(index=False))
    print("\nthreshold for Berlin only:",{h:round(((b.p>=h)==b.R).mean(),3) for h in(.4,.45,.5,.55)})
