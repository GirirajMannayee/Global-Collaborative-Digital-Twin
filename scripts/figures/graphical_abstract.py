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

summ=pd.read_csv("data/plant_summary_seed0.csv",index_col=0)
D=pd.read_csv("diagnosis_lopo_results.csv"); R=pd.read_csv("rul_results.csv").set_index("model"); S=pd.read_csv("optimisation_summary.csv").set_index("scenario"); P=pd.read_csv("maintenance_policy_results.csv").set_index("policy")
fig=plt.figure(figsize=(7.2,3.0)); ax=fig.add_axes([0,0,1,1]); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
ax.text(0.5,0.955,"One twin, many machines: a Global Collaborative Digital Twin",ha="center",fontsize=10,weight="bold")
# left: fleet map
m=fig.add_axes([0.02,0.12,0.30,0.70]); m.set_xlim(-180,180); m.set_ylim(-60,75)
for lat in [0,23.44,-23.44]: m.axhline(lat,color="#CCCCCC",lw=0.5,ls="--" if lat else "-")
for p,r in summ.iterrows():
    m.scatter(r.lon,r.lat,s=r.parts_day*0.6,c=PLANT_COL[p],marker=PLANT_MK[p],edgecolor="black",lw=0.5,zorder=3)
    m.text(r.lon,r.lat-15 if p not in ("P2","P6","P3") else r.lat+9,p,ha="center",fontsize=6.5,zorder=4)
m.set_xticks([]); m.set_yticks([]); m.minorticks_off()
m.set_title("128 CNC spindles, 8 plants, 4 continents\ndifferent climate, load, shifts, sensor bias",fontsize=7)
# middle: twin
box(ax,0.36,0.17,0.27,0.62,"",fc="#FBF1F7",ec="#B5197A",lw=1.5)
ax.text(0.495,0.72,"One logical GCDT",ha="center",fontsize=8.5,weight="bold",color="#7A0F52")
ax.text(0.495,0.635,"machine state per spindle:\nbaseline-referenced + filtered",ha="center",fontsize=6.8,va="center")
items=["diagnosis","RUL prognosis","anomaly detection","energy benchmarking","set-point optimisation","auto work-order log","shared solution library"]
for k,t in enumerate(items): ax.text(0.385,0.53-k*0.05,"• "+t,fontsize=6.8,va="center")
arrow(ax,(0.325,0.47),(0.355,0.47),lw=1.4); arrow(ax,(0.635,0.47),(0.665,0.47),lw=1.4)
# right: results cards
res=[("Unseen-plant diagnosis (macro-F1)",f"{D[D.model=='A'].f1m.mean():.2f} → {D[D.model=='E'].f1m.mean():.2f}"),
     ("RUL error (RMSE, days)",f"{R.loc['Site-level twins','rmse']:.1f} → {R.loc['GCDT (machine states)','rmse']:.1f}"),
     ("Energy per part",f"{S.loc['GCDT fleet optimisation','epp_change_pct']:.1f} %, output +{S.loc['GCDT fleet optimisation','parts_change_pct']:.0f} %"),
     ("Failures in 730 days",f"{int(P.loc['Reactive (run-to-failure)','failures'])} → {int(P.loc['GCDT predictive','failures'])}"),
     ("Work orders verified",f"{100*P.loc['GCDT predictive','wo_verified_share']:.1f} %")]
for k,(a,b) in enumerate(res):
    y=0.71-k*0.135
    box(ax,0.675,y,0.315,0.115,"",fc="#EEF7F1",ec="#009E73",lw=0.9)
    ax.text(0.69,y+0.078,a,fontsize=6.6,va="center"); ax.text(0.975,y+0.035,b,fontsize=8.5,va="center",ha="right",weight="bold",color="#00663F")
ax.text(0.5,0.04,"Python simulation, leave-one-plant-out validation, 730-day closed-loop maintenance",ha="center",fontsize=6.8,color="#4D4D4D")
os.makedirs("figures",exist_ok=True)
fig.savefig("figures/Graphical_Abstract.jpg",dpi=600,pil_kwargs={"quality":95})
print(check_figure(fig,"figures/Graphical_Abstract.jpg",final_width_in=7.2,min_pt=6.5)); plt.close(fig)
