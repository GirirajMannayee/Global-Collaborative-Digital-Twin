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
"""Step 2 - leave-one-plant-out diagnosis benchmark (Models A-E + two ablations), statistics (Tables 7-8, Figs 7-9)."""
from gcdt.core import *
from scipy import stats
t0=time.time(); rows=[]; PRED={}
for seed in ([0] if QUICK else range(3)):
    F, df, ev = gen(seed)
    for hp in (["P1","P2"] if QUICK else sorted(df.plant.unique())):
        tr = df[df.plant!=hp]; te_all = df[df.plant==hp]; te = te_all[te_all.day>=T0]; y = te.label.values
        P = {}
        P["A"] = independent(te_all).loc[te.index].values
        P["B"] = thresholds_predict(thresholds_fit(tr), te)
        P["C"] = hgb(seed).fit(tr[RAWF], tr.label).predict(te[RAWF])
        P["D"] = fedavg_mlp(tr, te, RAWF, seed=seed)
        P["E"] = hgb(seed).fit(tr[GCDT], tr.label).predict(te[GCDT])
        P["E_nofilter"] = hgb(seed).fit(tr[E_NOF], tr.label).predict(te[E_NOF])
        P["E_federated"] = fedavg_mlp(tr, te, GCDT, seed=seed)
        for k,p in P.items():
            r = metrics(y,p); r.update(model=k, seed=seed, plant=hp); rows.append(r)
        PRED[(seed,hp)] = (y, P)
        print(seed, hp, {k:round(f1_score(y,p,average="macro"),3) for k,p in P.items()}, round(time.time()-t0), flush=True)
RES = pd.DataFrame(rows); RES.to_csv("diagnosis_lopo_results.csv", index=False)
os.makedirs("data",exist_ok=True); pickle.dump(PRED, open("data/diagnosis_predictions.pkl","wb"))
cols=["acc","f1m","f1w","fault_recall","false_alarm_rate","exact_fault","missed","false_alerts","wrong_class"]
S=RES.groupby("model")[cols].agg(["mean","std"])
S[("f1m","ci95")]=RES.groupby("model").f1m.agg(lambda v: stats.t.ppf(0.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v)))
S.to_csv("diagnosis_summary.csv"); print(S.round(3).T)
if not QUICK:
    piv = RES[RES.model.isin(list("ABCDE"))].pivot_table(index=["seed","plant"], columns="model", values="f1m")
    fr = stats.friedmanchisquare(*[piv[m] for m in "ABCDE"]); ranks = piv.rank(axis=1, ascending=False).mean(); st=[]
    for m in "ABCD":
        d = piv["E"]-piv[m]; w = stats.wilcoxon(piv["E"], piv[m]); n=len(d)
        rk = stats.rankdata(np.abs(d)); rb = (rk[d>0].sum()-rk[d<0].sum())/(n*(n+1)/2)
        st.append(dict(comparison=f"E vs {m}", mean_diff=d.mean(), sd_diff=d.std(), W=w.statistic, p=w.pvalue, rank_biserial=rb, wins=int((d>0).sum()), n=n, mean_rank_other=ranks[m], mean_rank_E=ranks["E"]))
    ST=pd.DataFrame(st); o=np.argsort(ST.p.values); adj=np.empty(len(ST)); run=0
    for r,i in enumerate(o): run=max(run,min(1,(len(ST)-r)*ST.p.values[i])); adj[i]=run
    ST["p_holm"]=adj; ST["friedman_chi2"]=fr.statistic; ST["friedman_p"]=fr.pvalue
    ST.to_csv("statistical_tests.csv", index=False); print(ST.round(5).T)
