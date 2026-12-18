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
df0["epp"]=df0.energy/df0.parts

PL=sorted(df0.plant.unique())
fig,axs=plt.subplots(2,2,figsize=(7.2,5.2),sharex=True)
vars_=[("load","Spindle load factor (–)","Load regimes differ by plant"),("ambient","Ambient temperature (°C)","Plant mean ambient spans 10–30 °C"),
       ("vib","Vibration velocity RMS (mm/s)","Raw vibration carries site offsets"),("epp","Energy per part (kWh)","Energy per part is highest in 3-shift plants")]
for ax,(v,yl,tt),L in zip(axs.flat,vars_,"abcd"):
    data=[df0[df0.plant==p][v].values for p in PL]
    vp=ax.violinplot(data,showextrema=False,widths=0.8)
    for b,p in zip(vp["bodies"],PL): b.set_facecolor(PLANT_COL[p]); b.set_edgecolor("black"); b.set_linewidth(0.5); b.set_alpha(0.75)
    q=np.array([np.percentile(d,[25,50,75]) for d in data])
    ax.vlines(range(1,9),q[:,0],q[:,2],color="black",lw=2.2); ax.scatter(range(1,9),q[:,1],c="white",edgecolor="black",s=14,zorder=3)
    ax.set_ylabel(yl); ax.set_title(tt); panel_letter(ax,L,dx=-0.2)
    ax.set_xticks(range(1,9)); ax.set_xticklabels(PL); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
    ax.margins(y=0.04)
for ax in axs[1]: ax.set_xlabel("Plant")
fig.tight_layout()
print(save(fig,"Figure_4_operating_heterogeneity"))
