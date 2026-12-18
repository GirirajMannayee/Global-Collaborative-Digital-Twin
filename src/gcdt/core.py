
"""GCDT case study: experiment pipeline (stages 1-5). Run: exec with STAGE set."""
import os, time, pickle, json, numpy as np, pandas as pd, warnings
warnings.filterwarnings("ignore")
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor, RandomForestClassifier, IsolationForest
from sklearn.neural_network import MLPClassifier
from sklearn.metrics import f1_score, accuracy_score, precision_score, recall_score, roc_curve, roc_auc_score, precision_recall_curve, average_precision_score, r2_score, confusion_matrix
from gcdt.sim import *
CACHE = os.environ.get("CS_WORKDIR", os.getcwd())+"/.cache"; os.makedirs(CACHE, exist_ok=True); os.makedirs("data", exist_ok=True)
SN = [s+"_n" for s in SENSORS]
SPAN, LAG, T0 = 7, 14, 120
ALPHA = 2/(SPAN+1)
def add_filters(df):
    """twin state estimator: exponentially weighted mean (adjust=False, i.e. recursive) and 14-day trend per machine"""
    df = df.sort_values(["mi","day"]).copy()
    for c in SENSORS+SN:
        if c not in df: continue
        ew = df.groupby("mi")[c].transform(lambda x: x.ewm(alpha=ALPHA, adjust=False).mean())
        df[c+"_ew"] = ew; df[c+"_tr"] = (ew - ew.groupby(df.mi).shift(LAG)).fillna(0.0)
    return df
RAWF  = CONTEXT + SENSORS + [c+"_ew" for c in SENSORS] + [c+"_tr" for c in SENSORS]
GCDT  = CONTEXT + ["temp_rise"] + SN + [c+"_ew" for c in SN] + [c+"_tr" for c in SN]
E_NOF = CONTEXT + ["temp_rise"] + SN
def gen(seed, shift_mult=1.0, noise_mult=1.0, B=30):
    F = make_fleet(1000+seed, shift_mult=shift_mult)
    df, ev = simulate(F, days=730, seed=2000+seed, noise_mult=noise_mult)
    df = add_baseline(df, B=B); df = df[df.up==1].reset_index(drop=True)
    return F, add_filters(df), ev
def hgb(seed=0, it=250): return HistGradientBoostingClassifier(max_iter=it, learning_rate=0.08, max_leaf_nodes=31, class_weight="balanced", random_state=seed)
def metrics(y, p):
    fault = y>0; pf = p>0
    return dict(acc=accuracy_score(y,p), f1m=f1_score(y,p,average="macro"), f1w=f1_score(y,p,average="weighted"),
                prec_m=precision_score(y,p,average="macro",zero_division=0), rec_m=recall_score(y,p,average="macro",zero_division=0),
                fault_recall=(pf&fault).sum()/max(fault.sum(),1), false_alarm_rate=(pf&~fault).sum()/max((~fault).sum(),1),
                missed=int((~pf&fault).sum()), false_alerts=int((pf&~fault).sum()), wrong_class=int((pf&fault&(p!=y)).sum()),
                exact_fault=((p==y)&fault).sum()/max(fault.sum(),1), n=len(y), n_fault=int(fault.sum()))
def thresholds_fit(tr):
    h = tr[tr.label==0]; th = {}
    for col,cls,sign in [("vib_ew",1,1),("temp_rise_ew",2,1),("align_ew",3,1),("lube_ew",4,-1)]:
        th[cls]=(col,sign,(tr[tr.label==cls][col].median()+h[col].quantile(0.95 if sign>0 else 0.05))/2)
    return th
def thresholds_predict(th, te):
    sc = np.full((len(te),5), -np.inf)
    for cls,(col,sign,v) in th.items(): sc[:,cls] = sign*(te[col].values-v)
    return np.where(sc[:,1:].max(1)>0, 1+sc[:,1:].argmax(1), 0)
def fedavg_mlp(tr, te, feats, rounds=20, seed=0):
    plants = sorted(tr.plant.unique())
    mu = tr[feats].mean().values; sd = tr[feats].std().values+1e-9
    Xs = {p:((tr[tr.plant==p][feats].values-mu)/sd, tr[tr.plant==p].label.values) for p in plants}
    glob = MLPClassifier(hidden_layer_sizes=(48,24), learning_rate_init=0.003, random_state=seed)
    glob.partial_fit(Xs[plants[0]][0][:50], Xs[plants[0]][1][:50], classes=np.arange(5))
    for r in range(rounds):
        cs=[]; ins=[]; w=[]
        for p in plants:
            m = MLPClassifier(hidden_layer_sizes=(48,24), learning_rate_init=0.003, random_state=seed+r)
            m.partial_fit(Xs[p][0][:5], Xs[p][1][:5], classes=np.arange(5))
            m.coefs_=[c.copy() for c in glob.coefs_]; m.intercepts_=[c.copy() for c in glob.intercepts_]
            X,y = Xs[p]; idx = np.random.default_rng(seed*100+r).permutation(len(y))
            for b in range(0,len(y),256): m.partial_fit(X[idx[b:b+256]], y[idx[b:b+256]])
            cs.append(m.coefs_); ins.append(m.intercepts_); w.append(len(y))
        w=np.array(w)/sum(w)
        glob.coefs_=[sum(wi*c[l] for wi,c in zip(w,cs)) for l in range(len(glob.coefs_))]
        glob.intercepts_=[sum(wi*c[l] for wi,c in zip(w,ins)) for l in range(len(glob.intercepts_))]
    return glob.predict((te[feats].values-mu)/sd)
def independent(te_all):
    out = pd.Series(dtype=int)
    for mi,g in te_all.groupby("mi"):
        loc = g[g.day<T0]; tst = g[g.day>=T0]
        if loc.label.nunique()<2: p = np.full(len(tst), loc.label.mode().iloc[0])
        else: p = RandomForestClassifier(n_estimators=100, max_depth=8, random_state=0, n_jobs=1).fit(loc[RAWF], loc.label).predict(tst[RAWF])
        out = pd.concat([out, pd.Series(p, index=tst.index)])
    return out
