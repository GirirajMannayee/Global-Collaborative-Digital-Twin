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
from gcdt.figstyle import *; origin_style()
fig,ax=plt.subplots(figsize=(7.2,4.3)); ax.set_xlim(0,1); ax.set_ylim(0,1); ax.axis("off")
S=[("1  Fleet definition","8 plants, 128 spindles;\nclimate, load, shifts,\nage, dust, offsets","#EAF2FB","#0072B2"),
   ("2  Degradation physics","gamma-process wear of\n4 components + shocks;\nfailure when W ≥ 1","#EAF2FB","#0072B2"),
   ("3  Fleet data stream","730 days × 128 units,\n3 replicates; sensor,\ncontext, production","#EAF2FB","#0072B2"),
   ("4  Machine states","own baseline (B = 30 d)\nsubtracted per sensor:\n$x^{n}=x-\\tilde{x}^{(0)}$","#FBF1F7","#B5197A")]
for k,(a,b,fc,ec) in enumerate(S):
    x=0.06+k*0.235
    box(ax,x,0.76,0.205,0.21,f"{a}\n{b}",fc=fc,ec=ec,fs=6.5)
    if k<3: arrow(ax,(x+0.206,0.865),(x+0.234,0.865),lw=1.0)
br=[("5a  Diagnosis","LOPO, 5 models,\nmacro-F1"),("5b  Prognosis","RUL, RMSE,\nPHM score"),("5c  Anomaly","isolation forest,\nROC-AUC"),
    ("5d  Benchmarking","context EPI,\npeer groups"),("5e  Optimisation","surrogates +\nPareto set")]
for k,(a,b) in enumerate(br):
    x=0.06+k*0.19
    box(ax,x,0.47,0.17,0.17,f"{a}\n{b}",fc="#FFFFFF",ec="#B5197A",fs=6.5)
    arrow(ax,(0.86,0.76),(x+0.085,0.642),col="#777777",lw=0.7)
box(ax,0.06,0.12,0.27,0.22,"6  Decision layer\nfive maintenance policies,\n730 d, common random\nnumbers; auto work\norders, push / pull",fc="#EEF7F1",ec="#009E73",fs=6.5)
box(ax,0.36,0.12,0.27,0.22,"7  Knowledge library\nverified fixes, transfer\nscore $T=\\mathrm{Sim}\\cdot Q\\cdot E\\cdot(1-U)$,\nisolated vs shared",fc="#EEF7F1",ec="#009E73",fs=6.5)
box(ax,0.66,0.12,0.30,0.22,"8  Evaluation\nFriedman, Wilcoxon–Holm;\nlearning curve; shift,\nwindow and noise\nsensitivity",fc="#FFF6E5",ec="#E69F00",fs=6.5)
for k in range(5):
    x=0.06+k*0.19+0.085
    arrow(ax,(x,0.47),(0.195 if k<2 else 0.495 if k==2 else 0.81,0.342),col="#777777",lw=0.7)
arrow(ax,(0.332,0.23),(0.358,0.23)); arrow(ax,(0.632,0.23),(0.658,0.23))
ax.plot([0.495,0.495,0.025,0.025],[0.12,0.06,0.06,0.865],color="#009E73",lw=1.0,ls="--")
arrow(ax,(0.025,0.865),(0.058,0.865),col="#009E73",lw=1.0)
ax.text(0.04,0.025,"feedback: verified outcomes re-enter the fleet record and retrain the shared models",fontsize=6.5,color="#00663F")
print(save(fig,"Figure_2_methodology_flowchart"))
