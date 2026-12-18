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

import os
from gcdt.figstyle import *; origin_style()
fig,ax=plt.subplots(figsize=(7.2,4.4)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
plants=[("P1","hot-humid · 3 shifts"),("P2","temperate · 2 shifts"),("P3","continental · 2 shifts"),("P4","subtropical · 3 shifts"),
        ("P5","mild-humid · 2 shifts"),("P6","temperate · 2 shifts"),("P7","hot-dusty · 3 shifts"),("P8","dusty · 2 shifts")]
ax.text(0.11,0.975,"Layers 1–2: 8 plants × 16 spindles",ha="center",fontsize=7.5,weight="bold")
for k,(p,d) in enumerate(plants):
    y=0.865-k*0.105
    box(ax,0.005,y,0.215,0.088,f"{p} · Location {p[1]}\n{d}",fc="#F4F4F4",ec=PLANT_COL[p],fs=6.5,lw=1.2)
    arrow(ax,(0.222,y+0.044),(0.258,0.51),col="#888888",lw=0.6)
box(ax,0.258,0.30,0.095,0.42,"Edge\ngateways\n\nOPC UA /\nMQTT\n\ntime sync\n\nunit\nharmon-\nisation\n\nquality\nflags",fc="#EAF2FB",ec="#0072B2",fs=6.5)
arrow(ax,(0.355,0.51),(0.388,0.51),lw=1.2)
ax.add_patch(FancyBboxPatch((0.388,0.04),0.40,0.90,boxstyle="round,pad=0,rounding_size=0.02",fc="#FBF1F7",ec="#B5197A",lw=1.6,zorder=1))
ax.text(0.588,0.905,"Layers 3–5: one logical global collaborative twin",ha="center",fontsize=7.5,weight="bold",color="#7A0F52")
box(ax,0.40,0.73,0.185,0.14,"Fleet knowledge\nrepository\nmachine-days, events,\nwork orders, outcomes",fc="white",fs=6.5)
box(ax,0.592,0.73,0.185,0.14,"Machine-specific\nstates $S_i(t)$,\nreferenced to each\nmachine's baseline",fc="white",fs=6.5)
mods=[("Fault\ndiagnosis","5 classes"),("Prognosis","RUL (days)"),("Anomaly\ndetection","fleet-normal"),("Bench-\nmarking","context EPI"),("Set-point\noptimisation","Pareto"),("Solution\nlibrary","transfer score")]
for k,(a,b) in enumerate(mods):
    x=0.40+(k%3)*0.127; y=0.47 if k<3 else 0.25
    box(ax,x,y,0.117,0.19,f"{a}\n\n{b}",fc="#FFFFFF",ec="#B5197A",fs=6.5)
box(ax,0.40,0.065,0.375,0.15,"Learning modes\ncentralised pooling  |  federated averaging\n(raw data stay on site)  |  hybrid",fc="#F7E3EF",ec="#B5197A",fs=6.5)
arrow(ax,(0.49,0.73),(0.49,0.665),lw=0.8); arrow(ax,(0.685,0.73),(0.685,0.665),lw=0.8)
ax.text(0.90,0.975,"Layer 6: decisions",ha="center",fontsize=7.5,weight="bold")
outs=[("Push alerts","twin → machine\n(confidence ≥ 0.8)"),("Pull queries","operator → twin\n(each shift start)"),("Auto work orders","maintenance log,\npriority P1–P3"),("Set-point advice","speed, feed,\ncoolant per machine")]
for k,(a,b) in enumerate(outs):
    y=0.75-k*0.19
    box(ax,0.81,y,0.185,0.15,f"{a}\n{b}",fc="#EEF7F1",ec="#009E73",fs=6.5)
    arrow(ax,(0.79,0.51),(0.808,y+0.075),col="#555555",lw=0.7)
arrow(ax,(0.90,0.17),(0.70,0.04),col="#009E73",lw=1.1,rad=-0.35,ls="--")
ax.text(0.885,0.05,"verified outcomes\nupdate the library",fontsize=6.5,color="#00663F",ha="center")
print(save(fig,"Figure_1_GCDT_architecture"))
