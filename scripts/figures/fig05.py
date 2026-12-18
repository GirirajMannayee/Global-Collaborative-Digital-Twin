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

ex = [("P1-M05","P1 (Location 1)"),("P2-M07","P2 (Location 2)"),("P7-M02","P7 (Location 7)")]
COMPC={"wb":("Bearing","#0072B2","-"),"wt":("Cooling","#D55E00","--"),"wa":("Alignment","#009E73","-."),"we":("Lubrication","#CC79A7",":")}
fails=ev0[ev0.kind=="failure"]
fig,axs=plt.subplots(2,3,figsize=(7.2,4.6),sharex=True,sharey="row",gridspec_kw=dict(hspace=0.08,wspace=0.06))
for j,(m,lab) in enumerate(ex):
    g=dfall[dfall.machine==m]; mi=g.mi.iloc[0]
    ax=axs[0,j]
    for c,(n,col,ls) in COMPC.items(): ax.plot(g.day,g[c],color=col,ls=ls,lw=1.1,label=n)
    ax.axhline(0.6,color="#6B6B6B",lw=0.7,ls=(0,(2,2))); ax.axhline(1.0,color="black",lw=0.8)
    fd=fails[fails.mi==mi].day.values
    for d in fd: ax.axvline(d,color="#C00000",lw=0.6,alpha=0.6)
    ax.set_title(f"{lab}: {m.split('-')[1]} ({len(fd)} failure{'' if len(fd)==1 else 's'})",fontsize=8)
    ax2=axs[1,j]
    ax2.plot(g.day,g.vib,color="#8C8C8C",lw=0.4,alpha=0.8)
    ax2.plot(g.day,g.vib.rolling(14,center=True,min_periods=3).mean(),color="black",lw=1.1)
    for d in fd: ax2.axvline(d,color="#C00000",lw=0.6,alpha=0.6)
    ax2.set_xlabel("Day")
    if j==0:
        ax.set_ylabel("Health index $W$ (–)"); ax2.set_ylabel("Vibration RMS (mm/s)")
axs[0,0].text(20,0.62,"warning 0.6",fontsize=6.5,color="#6B6B6B"); axs[0,0].text(20,1.02,"failure 1.0",fontsize=6.5)
axs[0,2].legend(loc="upper right",fontsize=6.5,ncol=2,columnspacing=0.8,handlelength=2.2,bbox_to_anchor=(1.0,0.99))
axs[0,0].set_ylim(0,1.3); axs[0,0].set_xlim(0,729)
panel_letter(axs[0,0],"a",dx=-0.3); panel_letter(axs[1,0],"b",dx=-0.3)
print(save(fig,"Figure_5_degradation_trajectories"))
