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
t0=time.time(); folds=["P2"] if QUICK else ["P2","P4","P8"]
def evalcfg(shift=1.0, B=30, noise=1.0, models=("E",)):
    F,df,ev=gen(0, shift_mult=shift, noise_mult=noise, B=B); out={}
    for m in models:
        fs=GCDT if m=="E" else RAWF; f1=[]
        for hp in folds:
            tr=df[df.plant!=hp]; te=df[(df.plant==hp)&(df.day>=T0)]
            f1.append(f1_score(te.label, hgb(0,150).fit(tr[fs],tr.label).predict(te[fs]), average="macro"))
        out[m]=np.mean(f1)
    return out
sens=[]
for sm in ([1.0] if QUICK else [0,0.5,1,1.5,2]):
    for B in ([30] if QUICK else [5,10,30,60]):
        r=evalcfg(sm,B,models=("E","C") if B==30 else ("E",)); sens.append(dict(shift=sm,B=B,**{f"f1_{k}":v for k,v in r.items()}))
    print("shift",sm,round(time.time()-t0),"s",flush=True)
SENS=pd.DataFrame(sens); SENS.to_csv("sensitivity_shift_window.csv",index=False)
print(SENS.pivot(index="shift",columns="B",values="f1_E").round(3)); print(SENS[SENS.B==30][["shift","f1_C","f1_E"]].round(3))
noi=[]
for nm in ([1] if QUICK else [0.5,1,2,4]):
    r=evalcfg(1.0,30,nm,models=("C","E")); noi.append(dict(noise=nm,**{f"f1_{k}":v for k,v in r.items()})); print("noise",nm,flush=True)
NOI=pd.DataFrame(noi); NOI.to_csv("sensitivity_noise.csv",index=False); print(NOI.round(3)); print("stage5",round(time.time()-t0),"s")
