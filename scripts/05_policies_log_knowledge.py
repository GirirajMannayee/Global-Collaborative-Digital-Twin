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
from collections import deque
t0=time.time()
F0, df0, ev0 = gen(0)
COMP = ["Bearing wear","Thermal/cooling","Misalignment","Lubrication/energy"]
ACTION = {0:"Replace spindle bearing set; re-preload and run-in",1:"Flush coolant circuit; clean chiller heat exchanger",
          2:"Laser re-alignment of spindle and axis; check mounts",3:"Restore lubrication: replace oil, clean lines, check pump"}
base_med = df0[df0.day<30].groupby("mi")[SENSORS].median()          # commissioning baselines held by the twin
mGlobal = hgb(0).fit(df0[GCDT], df0.label)                          # shared GCDT model trained on all eight plants' history
recG = pd.read_csv("gcdt_recommended_setpoints.csv")
N=len(F0); DAYS=730; SIMSEED=777
class OnlineState:
    """recursive twin state per machine: EWMA of a signal set and 14-day trend (same estimator as in training)"""
    def __init__(self, k):
        self.ew=None; self.hist=deque(maxlen=LAG+1)
    def update(self, x, up):
        if self.ew is None: self.ew=x.copy()
        else: self.ew=np.where(up[:,None], ALPHA*x+(1-ALPHA)*self.ew, self.ew)
        self.hist.append(self.ew.copy())
        tr = self.ew-self.hist[0] if len(self.hist)==LAG+1 else np.zeros_like(self.ew)
        return self.ew, tr
def make_gcdt_policy(log):
    st=OnlineState(len(SN)); streak=np.zeros(N); last_c=np.full(N,-1); cool=np.zeros(N); queue=[]
    def pol(d, rec, state):
        nonlocal streak,last_c,cool,queue
        up=rec["up"]==1
        X=pd.DataFrame({k:rec[k] for k in CONTEXT+SENSORS})
        for s in SENSORS: X[s+"_n"]=X[s]-base_med[s].values
        ew,tr=st.update(X[SN].values, up)
        for j,c in enumerate(SN): X[c+"_ew"]=ew[:,j]; X[c+"_tr"]=tr[:,j]
        pr=mGlobal.predict_proba(X[GCDT]); c=pr[:,1:].argmax(1); pmax=pr[:,1:].max(1)
        flag=up&(pmax>=0.5)
        streak=np.where(flag&(c==last_c),streak+1,np.where(flag,1,0)); last_c=np.where(flag,c,-1); cool-=1
        for i in np.where((streak>=2)&(cool<=0))[0]:
            ch="push" if pmax[i]>=0.8 else "pull"
            queue.append((d+(1 if ch=="push" else 2), i, int(c[i]), ch, float(pmax[i]), d)); cool[i]=7; streak[i]=0
        acts=[]; keep=[]
        for q in queue:
            if q[0]<=d:
                i,k=q[1],q[2]; true=state["W"][i]
                log.append(dict(wo_day=d, detect_day=q[5], mi=i, machine=F0.machine[i], plant=F0.plant[i], diagnosis=COMP[k], confidence=round(q[4],3), channel=q[3],
                                priority=("P1-urgent" if q[4]>=0.9 else "P2-planned" if q[4]>=0.7 else "P3-review"), action=ACTION[k],
                                true_index=round(float(true[k]),3), verified=bool(true[k]>=0.45), worst_component=COMP[int(np.argmax(true))], worst_index=round(float(true.max()),3)))
                acts.append((i,k,"pm"))
            else: keep.append(q)
        queue=keep; return acts
    return pol
def tbm(d, rec, state): return [(i,k,"pm") for i,k in zip(*np.where(state["since"]>=150))]
def make_local_cbm(log):
    cols=["vib","temp_rise","align","lube"]; st=OnlineState(4); hist=[]; thr={}; streak=np.zeros(N); cool=np.zeros(N)
    def pol(d, rec, state):
        nonlocal streak,cool,thr
        up=rec["up"]==1; ew,_=st.update(np.c_[[rec[c] for c in cols]].T, up)
        if d<60: hist.append(ew.copy()); return []
        if d==60: a=np.array(hist); thr=dict(m=a.mean(0), s=a.std(0)+1e-9)
        Z=(ew-thr["m"])/thr["s"]; Z[:,3]=-Z[:,3]
        flag=(Z.max(1)>4)&up; streak=np.where(flag,streak+1,0); cool-=1; acts=[]
        for i in np.where((streak>=2)&(cool<=0))[0]:
            k=int(Z[i].argmax()); true=state["W"][i]
            log.append(dict(wo_day=d, mi=i, plant=F0.plant[i], diagnosis=COMP[k], verified=bool(true[k]>=0.45)))
            acts.append((i,k,"pm")); cool[i]=7; streak[i]=0
        return acts
    return pol
POL={}; LOGS={}
for name in ["Reactive (run-to-failure)","Time-based preventive (150 d)","Local-twin CBM","GCDT predictive","GCDT predictive + optimised set-points"]:
    log=[]; par=None
    if name.startswith("Reactive"): pol=lambda *a: []
    elif name.startswith("Time"): pol=tbm
    elif name.startswith("Local"): pol=make_local_cbm(log)
    else:
        pol=make_gcdt_policy(log)
        if "optimised" in name: par=dict(speed=recG.speed.values,feed=recG.feed.values,coolant=recG.coolant.values)
    t=time.time(); d,e=simulate(F0, days=DAYS, seed=SIMSEED, policy=pol, params=par)
    POL[name]=(d,e); LOGS[name]=pd.DataFrame(log); print(name, round(time.time()-t,1),"s", flush=True)
C_FAIL,C_WO,C_HR,C_KWH=9000,1800,350,0.12
sched=(F0.shifts.values*7.5*0.925).sum()*DAYS
pr=[]; CUM={}
for name,(d,e) in POL.items():
    nf=int((e.kind=="failure").sum()) if len(e) else 0; nwo=int((e.kind=="pm").sum()) if len(e) else 0
    down=48*nf+6*nwo; energy=d.energy.sum(); parts=d.parts.sum()
    co2=(d.groupby("mi").energy.sum().reindex(range(N)).fillna(0).values*F0.ef.values).sum()/1000
    maint=nf*(C_FAIL+48*C_HR)+nwo*(C_WO+6*C_HR)
    ec=pd.Series(0.0,index=range(DAYS))
    if len(e):
        cc=e.assign(c=np.where(e.kind=="failure",C_FAIL+48*C_HR,C_WO+6*C_HR)).groupby("day").c.sum(); ec.loc[cc.index]+=cc.values
    CUM[name]=ec.cumsum().values/1000
    lg=LOGS[name]
    pr.append(dict(policy=name, failures=nf, work_orders=nwo, downtime_h=down, availability=1-down/sched, energy_MWh=energy/1000, parts_k=parts/1000,
                   epp=energy/parts, co2_t=co2, maint_cost_kUSD=maint/1000, energy_cost_kUSD=energy*C_KWH/1000, total_cost_kUSD=(maint+energy*C_KWH)/1000,
                   wo_verified_share=(lg.verified.mean() if len(lg) else np.nan), push_share=((lg.channel=="push").mean() if len(lg) and "channel" in lg else np.nan)))
PR=pd.DataFrame(pr); PR.to_csv("maintenance_policy_results.csv",index=False); print(PR.round(3).T)
pd.DataFrame(CUM).to_csv("data/cumulative_maintenance_cost_kUSD.csv",index_label="day")
fbp=pd.DataFrame({n:(e[e.kind=="failure"].mi.map(F0.plant).value_counts() if len(e) else pd.Series(dtype=int)) for n,(d,e) in POL.items()}).reindex(sorted(F0.plant.unique())).fillna(0).astype(int)
fbp.to_csv("failures_by_plant_policy.csv"); print(fbp)
LOG=LOGS["GCDT predictive"].copy(); LOG.insert(0,"wo_id",[f"WO-27{i:05d}" for i in range(1,len(LOG)+1)])
LOG.to_csv("gcdt_maintenance_log.csv",index=False)
print("log entries", len(LOG), LOG.channel.value_counts().to_dict(), LOG.priority.value_counts().to_dict(), "verified share", round(LOG.verified.mean(),3))
print(LOG.groupby("diagnosis").verified.agg(["count","mean"]).round(3)); print(LOG.groupby("priority").verified.mean().round(3))
evg=POL["GCDT predictive"][1]; evg.to_csv("data/gcdt_policy_events.csv",index=False)
POL["GCDT predictive"][0][["day","mi","plant","label","up"]].to_csv(CACHE+"/gcdt_policy_daily.csv",index=False)
# ---------------- knowledge transfer: plant libraries vs shared library ----------------
ctxM=df0.merge(F0[["machine","dust"]],on="machine").groupby("mi")[["load","ambient","age","dust"]].mean(); Zc=(ctxM-ctxM.mean())/ctxM.std()
LV=LOG[LOG.verified]
EP=pd.concat([evg[evg.kind=="failure"][["day","mi","comp"]], LV.assign(day=LV.wo_day, comp=LV.diagnosis.map({c:i for i,c in enumerate(COMP)}))[["day","mi","comp"]]]).sort_values(["day","mi"]).reset_index(drop=True)
def run_library(shared, seed=3):
    rng=np.random.default_rng(seed); lib=[]; out=[]; trm=np.zeros((8,8),int)
    for _,ep in EP.iterrows():
        i=int(ep.mi); k=int(ep.comp); pi_=int(F0.plant[i][1])-1; best=None; bT=0.0
        for L in lib:
            if L["comp"]!=k or (not shared and L["plant"]!=pi_): continue
            sim=np.exp(-np.sum((Zc.loc[i].values-Zc.loc[L["mi"]].values)**2)/(2*1.5**2)); T=sim*0.9*min(1,L["n"]/3)*(1-0.1)
            if T>bT: bT,best=T,L
        u=rng.random(); r1=rng.lognormal(np.log(3.5),0.35); r2=rng.lognormal(np.log(16),0.45)
        if best is not None and bT>=0.25 and u<0.92:
            ttr=r1; reused=True; best["n"]+=1; trm[best["plant"],pi_]+=1
        else:
            ttr=r2; reused=False; lib.append(dict(comp=k,mi=i,plant=pi_,n=1))
        out.append(dict(day=int(ep.day), mi=i, plant=F0.plant[i], comp=k, ttr_h=ttr, reused=reused, T=bT))
    return pd.DataFrame(out), trm
KT={}
for nm,sh in {"Isolated plant libraries":False,"Shared GCDT library":True}.items():
    o,trm=run_library(sh); KT[nm]=(o,trm)
    print(nm,"episodes",len(o),"mean TTR h",round(o.ttr_h.mean(),2),"total h",round(o.ttr_h.sum(),1),"reuse",round(o.reused.mean(),3),"new investigations",int((~o.reused).sum()))
pd.concat({k:v[0] for k,v in KT.items()},names=["mode"]).reset_index(level=0).to_csv("knowledge_transfer_episodes.csv",index=False)
np.savetxt("data/transfer_matrix_shared.csv",KT["Shared GCDT library"][1],fmt="%d",delimiter=",")
print(KT["Shared GCDT library"][1]); print("cross-plant transfers", KT["Shared GCDT library"][1].sum()-np.trace(KT["Shared GCDT library"][1]))
# ---------------- delivery latency ----------------
rngl=np.random.default_rng(9); lat=[]
for _,w in LOG.iterrows():
    tday=rngl.uniform(0,24); starts=np.array([6,14,22][:int(F0.shifts[w.mi])])
    wait=min((s-tday)%24 for s in starts)
    pull=wait+rngl.lognormal(np.log(10/60),0.5); push=rngl.lognormal(np.log(1.5/60),0.4)+rngl.lognormal(np.log(12/60),0.6)
    lat.append(dict(wo_id=w.wo_id, plant=w.plant, confidence=w.confidence, pull_h=pull, push_h=push, hybrid_h=(push if w.confidence>=0.8 else pull)))
LAT=pd.DataFrame(lat); LAT.to_csv("delivery_latency.csv",index=False)
print(LAT[["pull_h","push_h","hybrid_h"]].describe(percentiles=[.5,.9,.95]).round(3)); print("stage4", round(time.time()-t0),"s")
