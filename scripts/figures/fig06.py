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

import os, numpy as np, pandas as pd
from gcdt.figstyle import *; origin_style()
from gcdt.sim import *
F0=make_fleet(1000); dfall,ev0=simulate(F0,days=730,seed=2000); df0=add_baseline(dfall,30); df0=df0[df0.up==1].copy()
from scipy.stats import gaussian_kde
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import cross_val_score
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import make_pipeline
h=df0[df0.label==0]
hs=pd.concat([g.sample(1500,random_state=0) for _,g in h.groupby("plant")])
acc={}
for nm,cols in [("raw",SENSORS),("state",[s+"_n" for s in SENSORS])]:
    acc[nm]=cross_val_score(make_pipeline(StandardScaler(),LogisticRegression(max_iter=2000)),hs[cols],hs.plant,cv=5).mean()
print("plant-identification accuracy from healthy sensor vectors:",{k:round(v,3) for k,v in acc.items()}, "chance 0.125")
PL=sorted(h.plant.unique())
fig,axs=plt.subplots(1,2,figsize=(7.2,4.2),sharey=True)
for ax,(col,xl,tt,key),L in zip(axs,[("vib","Vibration RMS on healthy days (mm/s)","Raw signal: plants sit at different levels","raw"),
                                    ("vib_n","Vibration minus machine baseline (mm/s)","Machine state: plants share one reference","state")],"ab"):
    x=np.linspace(h[col].quantile(0.002),h[col].quantile(0.998),400)
    for k,p in enumerate(PL[::-1]):
        d=h[h.plant==p][col].values; y=gaussian_kde(d)(x); y=y/y.max()*0.9
        ax.fill_between(x,k,k+y,color=PLANT_COL[p],alpha=0.75,lw=0.6,edgecolor="black",zorder=10-k)
        ax.plot([np.median(d)]*2,[k,k+0.9],color="black",lw=0.9,zorder=11)
    ax.set_yticks(range(len(PL))); ax.set_yticklabels(PL[::-1]); ax.tick_params(axis="y",which="minor",left=False,right=False)
    ax.set_xlabel(xl); ax.set_title(tt+f"\nplant identifiable from 6 sensors: {100*acc[key]:.0f} % (chance 12.5 %)",fontsize=8)
    ax.set_ylim(-0.1,len(PL)+0.1); panel_letter(ax,L,dx=-0.12)
axs[0].set_ylabel("Plant")
fig.tight_layout()
print(save(fig,"Figure_6_site_shift_ridgelines"))
