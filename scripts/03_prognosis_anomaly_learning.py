import os, sys
_here = os.path.dirname(os.path.abspath(__file__))
ROOT = _here
while not os.path.isdir(os.path.join(ROOT, "src", "gcdt")):
    ROOT = os.path.dirname(ROOT)
sys.path.insert(0, os.path.join(ROOT, "src"))
RESULTS = os.path.join(ROOT, "results"); os.makedirs(RESULTS, exist_ok=True); os.chdir(RESULTS)
os.environ.setdefault("CS_WORKDIR", RESULTS)
os.environ.setdefault("OMP_NUM_THREADS", "1")
QUICK = os.environ.get("GCDT_QUICK", "0") == "1"   # smoke-test mode: fewer seeds/folds (do not use for the paper)
"""Step 3 - RUL prognosis (Table 9, Fig 10), anomaly detection (Fig 11), permutation importance and learning curve (Fig 9)."""
from gcdt.core import *
from sklearn.inspection import permutation_importance
t0=time.time()
F0, df0, ev0 = gen(0)
dfr = df0.sort_values(["mi","day"]).copy(); dfr["rul"]=np.nan
fl = ev0[ev0.kind=="failure"]
for i,g in dfr.groupby("mi"):
    fd = np.sort(fl[fl.mi==i].day.values)
    if len(fd)==0: continue
    nxt = np.searchsorted(fd, g.day.values)
    dfr.loc[g.index,"rul"] = np.where(nxt<len(fd), fd[np.minimum(nxt,len(fd)-1)]-g.day.values, np.nan)
H=120; dfr["rul_c"]=dfr.rul.clip(upper=H)
lab = dfr[dfr.rul.notna()]; trn = lab[lab.day<450]; tst = lab[lab.day>=450].copy()
FR = GCDT+["since_b"]; FRraw = RAWF+["since_b"]
def reg(): return HistGradientBoostingRegressor(max_iter=300, learning_rate=0.08, random_state=0)
RULP={}; ps = pd.Series(index=tst.index, dtype=float)
for p in sorted(lab.plant.unique()):
    a=trn[trn.plant==p]; b=tst[tst.plant==p]
    if len(b)==0: continue
    ps.loc[b.index] = (reg().fit(a[FRraw],a.rul_c).predict(b[FRraw]) if len(a)>=200 else (a.rul_c.mean() if len(a) else H))
RULP["Site-level twins"]=ps.values
RULP["Fleet pooled (raw)"]=reg().fit(trn[FRraw],trn.rul_c).predict(tst[FRraw])
RULP["GCDT (machine states)"]=reg().fit(trn[FR],trn.rul_c).predict(tst[FR])
def phm(e): return np.where(e<0, np.exp(-e/13)-1, np.exp(e/10)-1)
yt=tst.rul_c.values; mask=tst.rul.values<=H; rr=[]
for k,pv in RULP.items():
    pv=np.clip(pv,0,H); tst[k]=pv; e=pv[mask]-yt[mask]; leads=[]
    for mi,g in tst[tst.rul<=H].groupby("mi"):
        g=g.assign(fday=(g.day+g.rul).round())
        for fd,gg in g.groupby("fday"):
            gg=gg.sort_values("day"); al=(gg[k]<30).astype(int).rolling(3).sum()>=3
            leads.append(gg.rul[al].max() if al.any() else 0)
    leads=np.array(leads)
    rr.append(dict(model=k, rmse=np.sqrt(np.mean(e**2)), mae=np.mean(np.abs(e)), r2=r2_score(yt[mask],pv[mask]), phm=np.mean(phm(e)),
                   lead_median=np.median(leads), share_warned_7d=np.mean(leads>=7), n_failures=len(leads), n_points=int(mask.sum())))
pd.DataFrame(rr).to_csv("rul_results.csv",index=False); print(pd.DataFrame(rr).round(3))
os.makedirs("data",exist_ok=True); tst[["mi","plant","day","rul","rul_c"]+list(RULP)].to_csv("data/rul_predictions_test.csv",index=False)
SNE=[c+"_ew" for c in SN]; SRE=[c+"_ew" for c in SENSORS]; sL=[]; sG=[]; ys=[]
for hp in (["P1","P2"] if QUICK else sorted(df0.plant.unique())):
    te_all=df0[df0.plant==hp]; trh=df0[(df0.plant!=hp)&(df0.label==0)]; gcols=SN+SNE+["load","speed","ambient"]
    iso_g=IsolationForest(n_estimators=200, random_state=0).fit(trh[gcols].sample(20000,random_state=0))
    for mi,g in te_all.groupby("mi"):
        loc=g[g.day<60]; tm=g[g.day>=T0]
        iso_l=IsolationForest(n_estimators=100, random_state=0).fit(loc[SENSORS+SRE])
        sL.append(-iso_l.score_samples(tm[SENSORS+SRE])); sG.append(-iso_g.score_samples(tm[gcols])); ys.append((tm.label>0).values.astype(int))
yA=np.concatenate(ys); sL=np.concatenate(sL); sG=np.concatenate(sG); ROC={}; an=[]
for k,s in {"Local twin (own first 60 d)":sL,"GCDT fleet-normal model":sG}.items():
    fpr,tpr,_=roc_curve(yA,s); pr,rc,_=precision_recall_curve(yA,s)
    sel=np.linspace(0,len(fpr)-1,400).astype(int); sel2=np.linspace(0,len(pr)-1,400).astype(int)
    ROC[k]=dict(fpr=fpr[sel],tpr=tpr[sel],prec=pr[sel2],rec=rc[sel2])
    an.append(dict(model=k, auc=roc_auc_score(yA,s), ap=average_precision_score(yA,s), prevalence=yA.mean(), n=len(yA)))
pd.DataFrame(an).to_csv("anomaly_results.csv",index=False); print(pd.DataFrame(an).round(4))
pickle.dump(ROC,open("data/roc_pr_curves.pkl","wb"))
tr=df0[df0.plant!="P1"]; te=df0[(df0.plant=="P1")&(df0.day>=T0)].sample(5000,random_state=0)
pi=permutation_importance(hgb(0).fit(tr[GCDT],tr.label), te[GCDT], te.label, scoring="f1_macro", n_repeats=(2 if QUICK else 8), random_state=0)
pd.DataFrame(dict(feature=GCDT,mean=pi.importances_mean,sd=pi.importances_std)).sort_values("mean",ascending=False).to_csv("permutation_importance.csv",index=False)
rngc=np.random.default_rng(5); lc=[]; plants=sorted(df0.plant.unique())
for hp in (plants[:1] if QUICK else plants):
    others=[p for p in plants if p!=hp]; te=df0[(df0.plant==hp)&(df0.day>=T0)]
    for k in ([1,7] if QUICK else range(1,8)):
        combos=[tuple(others)] if k==7 else [tuple(rngc.choice(others,k,replace=False)) for _ in range(2)]
        for cmb in combos:
            tr=df0[df0.plant.isin(cmb)]; p=hgb(0,150).fit(tr[GCDT],tr.label).predict(te[GCDT])
            lc.append(dict(held=hp,k=k,combo="+".join(cmb),n_machines=16*k,f1m=f1_score(te.label,p,average="macro"),acc=accuracy_score(te.label,p),classes_seen=int(tr.label.nunique())))
LC=pd.DataFrame(lc); LC.to_csv("learning_curve.csv",index=False); print(LC.groupby("k")[["f1m","acc"]].mean().round(3)); print(round(time.time()-t0),"s")
