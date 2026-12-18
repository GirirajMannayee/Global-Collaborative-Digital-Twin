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

summ=pd.read_csv("data/plant_summary_seed0.csv",index_col=0); PL=list(summ.index)
CITY={}
fig=plt.figure(figsize=(7.2,5.8)); gs=fig.add_gridspec(2,1,height_ratios=[1.05,1],hspace=0.45)
ax=fig.add_subplot(gs[0])
for lat in [0,23.44,-23.44]: ax.axhline(lat,color="#BBBBBB",lw=0.7,ls=(0,(4,3)) if lat else "-",zorder=0)
ax.text(-170,2,"Equator",fontsize=6.5,color="#6B6B6B"); ax.text(-30,25.5,"Tropic of Cancer",fontsize=6.5,color="#6B6B6B"); ax.text(-170,-21.5,"Tropic of Capricorn",fontsize=6.5,color="#6B6B6B")
off={"P1":(-10,-20,"right"),"P2":(10,2,"left"),"P3":(10,2,"left"),"P4":(12,-24,"left"),"P5":(10,-4,"left"),"P6":(-12,10,"right"),"P7":(-10,-20,"center"),"P8":(10,-4,"left")}
for p in PL:
    r=summ.loc[p]
    ax.scatter(r.lon,r.lat,s=r.parts_day*1.1,c=PLANT_COL[p],marker=PLANT_MK[p],edgecolor="black",lw=0.6,zorder=3,alpha=0.9)
    ox,oy,ha=off[p]
    ax.text(r.lon+ox,r.lat+oy,f"{p} (Location {p[1]})\n{r.ambient:.1f} °C, {int(r.shifts)} shifts",fontsize=6.5,zorder=4,ha=ha)
ax.set_xlim(-180,180); ax.set_ylim(-60,75); ax.set_xticks(range(-120,181,60)); ax.set_yticks(range(-30,76,30))
ax.set_xlabel("Longitude (°)"); ax.set_ylabel("Latitude (°)"); ax.set_title("Eight plants on four continents share one digital twin")
for sz,lab in [(170,"170"),(250,"250")]: ax.scatter([],[],s=sz*1.1,c="white",edgecolor="black",label=f"{lab} parts/machine-day")
ax.legend(loc="lower left",fontsize=7,labelspacing=1.2,borderpad=0.8)
panel_letter(ax,"a",dx=-0.07)
ax2=fig.add_subplot(gs[1])
cols=["ambient","rh","load","age","dust","fail_per_machine_year"]; names=["Ambient\n(°C)","RH\n(%)","Load\n(–)","Age\n(years)","Dust\nindex","Failures per\nmachine-year"]
M=summ[cols]; N=(M-M.min())/(M.max()-M.min())
for p in PL: ax2.plot(range(len(cols)),N.loc[p],color=PLANT_COL[p],marker=PLANT_MK[p],lw=1.4,ms=5,mec="black",mew=0.4,label=p)
for j,c in enumerate(cols):
    ax2.axvline(j,color="#888888",lw=0.7,zorder=0)
    ax2.text(j,-0.12,f"min {M[c].min():.2g}",ha="center",va="top",fontsize=6.5,color="#6B6B6B")
    ax2.text(j,1.13,f"max {M[c].max():.2g}",ha="center",va="bottom",fontsize=6.5,color="#6B6B6B")
ax2.set_xticks(range(len(cols))); ax2.set_xticklabels(names); ax2.tick_params(axis="x",which="both",top=False,length=0,pad=16)
ax2.set_xlim(-0.35,5.35); ax2.set_ylim(-0.08,1.08); ax2.set_ylabel("Scaled plant mean"); ax2.minorticks_off()
ax2.set_title("Operating context differs widely between plants",pad=18)
ax2.legend(ncol=1,loc="center left",bbox_to_anchor=(1.01,0.5),fontsize=7,handlelength=1.6)
panel_letter(ax2,"b",dx=-0.07)
print(save(fig,"Figure_3_global_fleet_context"))
