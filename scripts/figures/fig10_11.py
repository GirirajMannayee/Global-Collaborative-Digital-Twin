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
T=pd.read_csv("data/rul_predictions_test.csv"); R=pd.read_csv("rul_results.csv")
MODS=["Site-level twins","Fleet pooled (raw)","GCDT (machine states)"]; COL={MODS[0]:"#8C8C8C",MODS[1]:"#56B4E9",MODS[2]:"#B5197A"}; MK={MODS[0]:"s",MODS[1]:"o",MODS[2]:"*"}
H=120; m=T[T.rul<=H]
fig=plt.figure(figsize=(7.2,5.8)); gs=fig.add_gridspec(2,2,hspace=0.75,wspace=0.32)
ax=fig.add_subplot(gs[0,0])
hb=ax.hexbin(m.rul_c,m[MODS[2]],gridsize=28,cmap="RdPu",mincnt=1,extent=(0,120,0,120),linewidths=0.1)
ax.plot([0,120],[0,120],color="black",lw=0.9,ls="--"); ax.set_xlim(0,120); ax.set_ylim(0,120)
ax.set_xlabel("True RUL (days)"); ax.set_ylabel("Predicted RUL (days)"); ax.set_title(f"GCDT RUL estimates scatter widely")
r=R.set_index("model").loc[MODS[2]]
ax.text(4,112,f"RMSE {r.rmse:.1f} d, $R^2$ {r.r2:.2f}",fontsize=7,va="top")
cb=fig.colorbar(hb,ax=ax,pad=0.02); cb.set_label("Test points per cell")
panel_letter(ax,"a",dx=-0.22)
ax=fig.add_subplot(gs[0,1]); bins=np.arange(0,121,20); mid=(bins[:-1]+bins[1:])/2
for k in MODS:
    e=[]
    for lo,hi in zip(bins[:-1],bins[1:]):
        s=m[(m.rul_c>=lo)&(m.rul_c<hi)]; e.append(np.sqrt(np.mean((s[k]-s.rul_c)**2)))
    ax.plot(mid,e,color=COL[k],marker=MK[k],ms=6 if k!=MODS[2] else 9,mec="black",mew=0.5,lw=1.4,label=k)
ax.set_xlabel("True RUL bin centre (days)"); ax.set_ylabel("RMSE in bin (days)"); ax.set_title("Fleet models cut error when RUL < 80 d")
ax.set_xticks(mid); ax.legend(fontsize=6.5,loc="upper left"); ax.set_ylim(0,None)
panel_letter(ax,"b",dx=-0.2)
ax=fig.add_subplot(gs[1,:])
x=np.arange(len(MODS)); w=0.26
vals=[("rmse","RMSE (d)"),("mae","MAE (d)")]
for j,(c,lab) in enumerate(vals):
    for i,k in enumerate(MODS):
        v=R.set_index("model").loc[k,c]
        ax.bar(j*1.2+i*w,v,w*0.92,color=COL[k],edgecolor="black",lw=0.5,hatch=["//","..",""][i],label=k if j==0 else None)
        ax.text(j*1.2+i*w,v+0.8,f"{v:.1f}",ha="center",fontsize=6.5)
ax.set_xticks([w,1.2+w]); ax.set_xticklabels(["RMSE","MAE"]); ax.set_ylabel("Prognostic error (days)"); ax.minorticks_off(); ax.tick_params(axis="y",which="minor",left=True)
ax2=ax.twinx(); ax2.spines["right"].set_visible(True)
for i,k in enumerate(MODS):
    v=100*R.set_index("model").loc[k,"share_warned_7d"]
    ax2.bar(2.6+i*w,v,w*0.92,color=COL[k],edgecolor="black",lw=0.5,hatch=["//","..",""][i])
    ax2.text(2.6+i*w,v+1.2,f"{v:.0f} %",ha="center",fontsize=6.5)
ax2.set_ylabel("Failures warned ≥ 7 d ahead (%)"); ax2.set_ylim(0,70); ax.set_ylim(0,58)
ax.set_xticks([w,1.2+w,2.6+w]); ax.set_xticklabels(["RMSE (left axis)","MAE (left axis)","Early warning (right axis)"])
ax.set_xlim(-0.3,3.45); ax.legend(loc="upper center",fontsize=6.5,ncol=3,bbox_to_anchor=(0.5,1.16))
ax.set_title("Pooled fleet history cuts RUL error and raises early warnings",loc="left",pad=26)
panel_letter(ax,"c",dx=-0.085)
print(save(fig,"Figure_10_RUL_prognosis"))
print(R.round(3).to_string())
ROC=pickle.load(open("data/roc_pr_curves.pkl","rb")); A=pd.read_csv("anomaly_results.csv").set_index("model")
fig,axs=plt.subplots(1,2,figsize=(7.2,3.4))
cols={"Local twin (own first 60 d)":("#8C8C8C","--"),"GCDT fleet-normal model":("#B5197A","-")}
for k,(c,ls) in cols.items():
    axs[0].plot(ROC[k]["fpr"],ROC[k]["tpr"],color=c,ls=ls,lw=1.6,label=f"{k} (AUC {A.loc[k,'auc']:.3f})")
    axs[1].plot(ROC[k]["rec"],ROC[k]["prec"],color=c,ls=ls,lw=1.6,label=f"{k} (AP {A.loc[k,'ap']:.3f})")
axs[0].plot([0,1],[0,1],color="#6B6B6B",lw=0.7,ls=":"); axs[0].text(0.62,0.52,"chance",fontsize=6.5,color="#6B6B6B",rotation=33)
prev=A.prevalence.iloc[0]; axs[1].axhline(prev,color="#6B6B6B",lw=0.7,ls=":"); axs[1].text(0.02,prev+0.02,f"prevalence {prev:.2f}",fontsize=6.5,color="#6B6B6B")
axs[0].set_xlabel("False-positive rate"); axs[0].set_ylabel("True-positive rate"); axs[0].set_title("ROC: fleet-normal model separates faults")
axs[1].set_xlabel("Recall"); axs[1].set_ylabel("Precision"); axs[1].set_title("Precision–recall on fault days")
for ax,L in zip(axs,"ab"): ax.set_xlim(-0.01,1.01); ax.set_ylim(-0.01,1.02); ax.legend(loc="lower right" if L=="a" else "lower left",fontsize=6.5); panel_letter(ax,L,dx=-0.18)
fig.tight_layout(); print(save(fig,"Figure_11_anomaly_detection"))
