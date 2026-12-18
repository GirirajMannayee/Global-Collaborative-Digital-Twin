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
from gcdt.core import *
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler
from scipy import stats
t0=time.time()
F0, df0, ev0 = gen(0)
d0 = df0.merge(F0[["machine","dust","shifts"]], on="machine")
d0["epp"] = d0.energy/d0.parts
# ---------------- context-normalised energy benchmarking ----------------
CTX_B = ["load","ambient","rh","age","speed","feed","coolant","dust","shifts"]
heal = d0[d0.label==0]
mB = HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(heal[CTX_B], heal.epp)
last = d0[d0.day>=640].copy(); last["epp_hat"]=mB.predict(last[CTX_B])
BM = last.groupby(["mi","machine","plant"]).agg(epp=("epp","mean"), epp_hat=("epp_hat","mean"), load=("load","mean"), ambient=("ambient","mean"),
        age=("age","mean"), dust=("dust","mean"), fault_share=("label",lambda x:(x>0).mean()), we=("we","mean"), wb=("wb","mean")).reset_index()
BM["EPI"] = BM.epp/BM.epp_hat
km = KMeans(4, n_init=20, random_state=0).fit(StandardScaler().fit_transform(BM[["load","ambient","age","dust"]]))
BM["peer_group"]=km.labels_+1
BM["raw_rank"]=BM.epp.rank(); BM["ctx_rank"]=BM.EPI.rank()
BM.to_csv("benchmarking_epi.csv",index=False)
print("EPI min/max", round(BM.EPI.min(),3), round(BM.EPI.max(),3), "n EPI>1.05:", int((BM.EPI>1.05).sum()), "n EPI<0.95:", int((BM.EPI<0.95).sum()))
print("Spearman EPI vs lubrication index we:", stats.spearmanr(BM.EPI,BM.we))
print("Spearman raw energy/part vs load:", stats.spearmanr(BM.epp,BM.load), " EPI vs load:", stats.spearmanr(BM.EPI,BM.load))
print("Spearman raw rank vs EPI rank:", stats.spearmanr(BM.raw_rank,BM.ctx_rank))
print(BM.groupby("peer_group")[["load","ambient","age","dust","EPI"]].mean().round(3), BM.peer_group.value_counts().sort_index().to_dict())
print(BM.groupby("peer_group").plant.agg(lambda x: dict(x.value_counts())).to_dict())
# ---------------- fleet surrogates and set-point optimisation ----------------
XO = ["speed","feed","coolant","load","ambient","rh","age","dust","shifts","wb","wt","wa","we"]
surr = {t:HistGradientBoostingRegressor(max_iter=300, random_state=0).fit(d0[XO], d0[t]) for t in ["epp","db","parts","defect"]}
ctx_m = d0.groupby("mi")[["load","ambient","rh","age","dust","shifts"]].mean()
rngo=np.random.default_rng(7); NC=3000
cand = np.c_[rngo.uniform(0.75,1.10,NC), rngo.uniform(0.75,1.12,NC), rngo.uniform(16,26,NC)]
def pareto_mask(Y):
    n=len(Y); keep=np.ones(n,bool)
    for i in range(n):
        if keep[i] and (np.all(Y<=Y[i],1)&np.any(Y<Y[i],1)).any(): keep[i]=False
    return keep
WSTATE=(0.3,0.3,0.2,0.3)
def evalp(models, mi, S):
    cx=ctx_m.loc[mi]
    X=pd.DataFrame(np.c_[S, np.tile([cx.load,cx.ambient,cx.rh,cx.age,cx.dust,cx.shifts,*WSTATE],(len(S),1))], columns=XO)
    return {t:models[t].predict(X) for t in models}
def recommend(models, mi, u0):
    base=evalp(models,mi,np.array([u0])); Yc=evalp(models,mi,cand)
    ok=(Yc["parts"]>=0.98*base["parts"][0])&(Yc["defect"]<=base["defect"][0]*1.05)
    pm=pareto_mask(np.c_[Yc["epp"],Yc["db"],-Yc["parts"],Yc["defect"]])
    J=0.5*Yc["epp"]/base["epp"][0]+0.5*Yc["db"]/base["db"][0]; J[~(ok&pm)]=np.inf
    if not np.isfinite(J).any(): return np.array(u0), base, None, Yc, pm, ok
    j=int(np.argmin(J)); return cand[j], base, {t:Yc[t][j] for t in Yc}, Yc, pm, ok
recG=[]; recL=[]
for mi in range(len(F0)):
    u0=(F0.s0[mi],F0.f0[mi],F0.c0[mi])
    r,base,pred,Yc,pm,ok = recommend(surr, mi, u0)
    recG.append(dict(mi=mi, machine=F0.machine[mi], plant=F0.plant[mi], s0=u0[0], f0=u0[1], c0=u0[2], speed=r[0], feed=r[1], coolant=r[2],
                     base_epp=base["epp"][0], pred_epp=pred["epp"] if pred else base["epp"][0], base_db=base["db"][0], pred_db=pred["db"] if pred else base["db"][0],
                     base_parts=base["parts"][0], pred_parts=pred["parts"] if pred else base["parts"][0], n_pareto=int(pm.sum()), n_feasible_pareto=int((pm&ok).sum())))
    if F0.machine[mi]=="P1-M03":
        pickle.dump(dict(cand=cand,Y=Yc,pm=pm,ok=ok,rec=r,base={k:v[0] for k,v in base.items()},u0=u0), open("data/pareto_example_P1-M03.pkl","wb"))
    g=d0[d0.mi==mi]
    lm={t:HistGradientBoostingRegressor(max_iter=80, random_state=0, min_samples_leaf=10).fit(g[XO], g[t]) for t in ["epp","db","parts","defect"]}
    rl,*_ = recommend(lm, mi, u0); recL.append(dict(mi=mi, speed=rl[0], feed=rl[1], coolant=rl[2]))
recG=pd.DataFrame(recG); recL=pd.DataFrame(recL)
print("optimisation done", round(time.time()-t0), "s; median feasible Pareto points", recG.n_feasible_pareto.median())
def run_params(par, seed=555):
    d,e = simulate(F0, days=365, seed=seed, params=par, policy=lambda *a: [])
    return d[d.up==1], e
SCEN={"Baseline (habitual set-points)":dict(speed=F0.s0.values,feed=F0.f0.values,coolant=F0.c0.values),
      "Local-twin optimisation":dict(speed=recL.speed.values,feed=recL.feed.values,coolant=recL.coolant.values),
      "GCDT fleet optimisation":dict(speed=recG.speed.values,feed=recG.feed.values,coolant=recG.coolant.values)}
VAL={}; MACH={}
for name,par in SCEN.items():
    d,e=run_params(par)
    agg=d.groupby("plant").agg(energy=("energy","sum"), parts=("parts","sum"), db=("db","mean"), defect=("defect","mean"))
    agg["epp"]=agg.energy/agg.parts
    agg["failures"]=(e[e.kind=="failure"].mi.map(F0.plant).value_counts().reindex(agg.index).fillna(0) if len(e) else 0)
    agg["co2_t"]=agg.energy*F0.groupby("plant").ef.first().reindex(agg.index)/1000
    VAL[name]=agg
    MACH[name]=d.groupby("mi").apply(lambda g: pd.Series(dict(epp=g.energy.sum()/g.parts.sum(), parts=g.parts.sum(), db=g.db.mean())))
OPT=pd.concat(VAL,names=["scenario"]).reset_index(); OPT.to_csv("optimisation_validation_by_plant.csv",index=False)
b=VAL["Baseline (habitual set-points)"]
summ=[]
for name,v in VAL.items():
    summ.append(dict(scenario=name, energy_MWh=v.energy.sum()/1000, parts_k=v.parts.sum()/1000, epp=v.energy.sum()/v.parts.sum(),
        epp_change_pct=100*(v.energy.sum()/v.parts.sum()/(b.energy.sum()/b.parts.sum())-1), parts_change_pct=100*(v.parts.sum()/b.parts.sum()-1),
        wear_change_pct=100*(v.db.mean()/b.db.mean()-1), defect_change_pct=100*(v.defect.mean()/b.defect.mean()-1),
        failures=int(v.failures.sum()), co2_t=v.co2_t.sum(), co2_change_pct=100*(v.co2_t.sum()/b.co2_t.sum()-1)))
    print(name, "epp % by plant", (100*(v.epp/b.epp-1)).round(2).to_dict())
SUM=pd.DataFrame(summ); SUM.to_csv("optimisation_summary.csv",index=False); print(SUM.round(3).T)
recG["real_epp"]=MACH["GCDT fleet optimisation"].epp.values; recG["real_base_epp"]=MACH["Baseline (habitual set-points)"].epp.values
recG["real_db"]=MACH["GCDT fleet optimisation"].db.values; recG["real_base_db"]=MACH["Baseline (habitual set-points)"].db.values
recG["local_real_epp"]=MACH["Local-twin optimisation"].epp.values
recG.to_csv("gcdt_recommended_setpoints.csv",index=False); recL.to_csv("data/local_twin_setpoints.csv",index=False)
pc=100*(recG.pred_epp/recG.base_epp-1); rc=100*(recG.real_epp/recG.real_base_epp-1)
print("predicted vs realised machine-level epp change: r =", round(np.corrcoef(pc,rc)[0,1],3), "mean pred", round(pc.mean(),2), "mean real", round(rc.mean(),2))
print("share of machines with realised epp reduction: GCDT", round((rc<0).mean(),3), " local", round((recG.local_real_epp<recG.real_base_epp).mean(),3))
print("stage3 total", round(time.time()-t0),"s")
