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
import os, pickle, numpy as np, pandas as pd
from gcdt.figstyle import *; origin_style()
from sklearn.metrics import confusion_matrix
from scipy import stats
CACHE=os.environ.get("CS_WORKDIR",".")+"/.cache"
RES=pd.read_csv("diagnosis_lopo_results.csv")
M5=list("ABCDE")
# ================= Figure 7 =================
fig,axs=plt.subplots(1,2,figsize=(7.2,3.6),gridspec_kw=dict(width_ratios=[1.25,1]))
ax=axs[0]; rng=np.random.default_rng(1)
for j,m in enumerate(M5):
    v=RES[RES.model==m].f1m.values
    ax.scatter(j+rng.uniform(-0.18,0.18,len(v)),v,s=12,c=MODEL_COL[m],marker=MODEL_MK[m],alpha=0.55,lw=0.3,edgecolor="black",zorder=2)
    mu=v.mean(); ci=stats.t.ppf(0.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    ax.errorbar(j+0.32,mu,yerr=ci,fmt="o",color="black",ms=4.5,capsize=2.5,lw=1.1,zorder=3)
    ax.text(j+0.32,mu+ci+0.025,f"{mu:.2f}",ha="center",fontsize=7)
ax.set_xticks(range(5)); ax.set_xticklabels(["A\nIndep.","B\nRules","C\nPooled","D\nFedAvg","E\nGCDT"]); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
ax.set_ylabel("Macro-F1 on held-out plant"); ax.set_ylim(0,1.0); ax.set_xlim(-0.5,4.7)
ax.set_title("Fleet learning lifts diagnosis on unseen plants")
ax.text(0.02,0.97,"n = 24 folds (8 plants × 3 replicates)\nblack: mean ± 95 % CI",transform=ax.transAxes,va="top",fontsize=6.5,color="#4D4D4D")
panel_letter(ax,"a",dx=-0.16)
ax=axs[1]
for m in M5:
    g=RES[RES.model==m]
    ax.scatter(100*g.false_alarm_rate,100*g.fault_recall,s=10,c=MODEL_COL[m],marker=MODEL_MK[m],alpha=0.35,lw=0)
    ax.scatter(100*g.false_alarm_rate.mean(),100*g.fault_recall.mean(),s=70,c=MODEL_COL[m],marker=MODEL_MK[m],edgecolor="black",lw=0.8,zorder=3,label=MODEL_LAB[m])
ax.set_xlabel("False-alarm rate on healthy days (%)"); ax.set_ylabel("Fault recall (%)"); ax.set_title("Recall–false-alarm trade-off")
ax.set_xlim(-2,45); ax.set_ylim(-3,103)
ax.legend(loc="lower right",fontsize=6.5,handletextpad=0.3,borderaxespad=0.3)
panel_letter(ax,"b",dx=-0.18)
fig.tight_layout(); print(save(fig,"Figure_7_diagnostic_performance"))
# ================= Figure 8 =================
PRED=pickle.load(open("data/diagnosis_predictions.pkl","rb"))
CL=["Healthy","Bearing","Thermal","Misalign.","Lubric."]
fig,axs=plt.subplots(2,2,figsize=(7.2,6.4))
for ax,m,L in zip(axs.flat,["A","B","D","E"],"abcd"):
    cm=np.zeros((5,5))
    for (s,p),(y,P) in PRED.items(): cm+=confusion_matrix(y,P[m],labels=range(5))
    cmn=cm/cm.sum(1,keepdims=True)
    im=ax.imshow(cmn,cmap="Blues",vmin=0,vmax=1)
    for i in range(5):
        for j in range(5):
            ax.text(j,i,f"{100*cmn[i,j]:.0f}",ha="center",va="center",fontsize=7,color="white" if cmn[i,j]>0.55 else "black")
    ax.set_xticks(range(5)); ax.set_yticks(range(5)); ax.set_xticklabels(CL,rotation=30,ha="right"); ax.set_yticklabels(CL)
    ax.minorticks_off(); ax.tick_params(top=False,right=False)
    ax.set_title(MODEL_LAB[m].split(": ")[1]+f", macro-F1 {RES[RES.model==m].f1m.mean():.2f}",fontsize=8)
    if L in "cd": ax.set_xlabel("Predicted class")
    if L in "ac": ax.set_ylabel("True class")
    panel_letter(ax,L,dx=-0.36)
cb=fig.colorbar(im,ax=axs,shrink=0.6,pad=0.02); cb.set_label("Share of true-class days (%)"); cb.set_ticks([0,0.25,0.5,0.75,1]); cb.set_ticklabels(["0","25","50","75","100"])
print(save(fig,"Figure_8_confusion_matrices"))
# ================= Figure 9 =================
LC=pd.read_csv("learning_curve.csv"); PI=pd.read_csv("permutation_importance.csv")
fig=plt.figure(figsize=(7.2,5.6)); gs=fig.add_gridspec(2,2,height_ratios=[1,1.05],hspace=0.5,wspace=0.55)
ax=fig.add_subplot(gs[0,0])
g=LC.groupby("k").f1m; mu=g.mean(); sd=g.std(); n=g.count()
for k,grp in LC.groupby("held"):
    gg=grp.groupby("k").f1m.mean(); ax.plot(gg.index,gg.values,color="#BBBBBB",lw=0.7,zorder=1)
ax.fill_between(mu.index,mu-sd,mu+sd,color=MODEL_COL["E"],alpha=0.18,lw=0)
ax.plot(mu.index,mu.values,color=MODEL_COL["E"],marker="o",ms=4.5,lw=1.6,mec="black",mew=0.5)
a=RES[RES.model=="A"].f1m.mean(); ax.axhline(a,color=MODEL_COL["A"],ls="--",lw=1); ax.text(7,a+0.02,"independent twins",ha="right",fontsize=6.5,color="#4D4D4D")
ax.set_xlabel("Plants contributing data (16 machines each)"); ax.set_ylabel("Macro-F1 on held-out plant"); ax.set_xticks(range(1,8))
ax.set_ylim(0,1); ax.set_title("More connected plants, better diagnosis"); panel_letter(ax,"a",dx=-0.22)
ax=fig.add_subplot(gs[0,1])
var=[("E","GCDT states\n(baseline + filter)"),("E_nofilter","baseline only,\nno filter"),("C","raw + filter,\npooled"),("E_federated","GCDT states,\nfederated"),("D","raw + filter,\nfederated")]
for i,(m,lab) in enumerate(var):
    v=RES[RES.model==m].f1m; ci=stats.t.ppf(0.975,len(v)-1)*v.std(ddof=1)/np.sqrt(len(v))
    col={"E":"#B5197A","E_nofilter":"#E7A9CF","C":MODEL_COL["C"],"E_federated":"#6A3D9A","D":MODEL_COL["D"]}[m]
    ax.errorbar(v.mean(),i,xerr=ci,fmt="o",ms=5,color=col,mec="black",mew=0.5,capsize=2.5)
    ax.text(v.mean()+ci+0.006,i,f"{v.mean():.3f}",va="center",fontsize=6.5)
ax.set_yticks(range(len(var))); ax.set_yticklabels([l for _,l in var],fontsize=7); ax.invert_yaxis(); ax.minorticks_off()
ax.set_xlabel("Macro-F1 (mean ± 95 % CI, 24 folds)"); ax.set_title("Ablation of the machine state"); panel_letter(ax,"b",dx=-0.42)
ax.margins(x=0.25)
ax=fig.add_subplot(gs[1,:])
top=PI.head(12).iloc[::-1]
nice=lambda f: f.replace("_n_ew"," state (filtered)").replace("_n_tr"," state trend").replace("_n"," state").replace("temp_rise","temperature rise").replace("vib","vibration").replace("lube","lubrication flow").replace("align","alignment")
ax.barh(range(len(top)),top["mean"],xerr=top["sd"],color=[MODEL_COL["E"] if "_ew" in f else "#D9A3C6" for f in top.feature],edgecolor="black",lw=0.5,capsize=2)
ax.set_yticks(range(len(top))); ax.set_yticklabels([nice(f) for f in top.feature],fontsize=7); ax.minorticks_off()
ax.set_xlabel("Drop in macro-F1 when the feature is permuted"); ax.set_title("Filtered machine states carry the diagnostic signal (held-out P1)")
panel_letter(ax,"c",dx=-0.1)
print(save(fig,"Figure_9_learning_ablation_importance"))
