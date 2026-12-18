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
BM=pd.read_csv("benchmarking_epi.csv"); PG_COL={1:"#56B4E9",2:"#D55E00",3:"#009E73",4:"#6A3D9A"}; PG_MK={1:"o",2:"s",3:"^",4:"D"}
# ================= Figure 12 =================
fig=plt.figure(figsize=(7.2,5.6)); gs=fig.add_gridspec(2,2,height_ratios=[1,1],hspace=0.5,wspace=0.3)
for j,(col,yl,tt,L) in enumerate([("epp","Energy per part (kWh)","Raw energy per part follows load","a"),("EPI","Energy performance index (–)","Context-normalised EPI does not","b")]):
    ax=fig.add_subplot(gs[0,j])
    for p in sorted(BM.plant.unique()):
        g=BM[BM.plant==p]; ax.scatter(g.load,g[col],s=22,c=PLANT_COL[p],marker=PLANT_MK[p],edgecolor="black",lw=0.4,label=p)
    r=np.corrcoef(BM.load.rank(),BM[col].rank())[0,1]
    ax.text(0.03,0.95,f"Spearman ρ = {r:.2f}",transform=ax.transAxes,fontsize=7,va="top")
    if col=="EPI": ax.axhline(1,color="black",lw=0.8); ax.axhline(1.05,color="#C00000",lw=0.8,ls="--"); ax.text(0.03,1.053,"review threshold 1.05",fontsize=6.5,ha="left",va="bottom",color="#C00000",transform=ax.get_yaxis_transform())
    ax.set_xlabel("Mean spindle load factor (–)"); ax.set_ylabel(yl); ax.set_title(tt); ax.margins(0.06); panel_letter(ax,L,dx=-0.2)
fig.axes[0].legend(ncol=2,fontsize=6.5,loc="lower right",columnspacing=0.6,handletextpad=0.2)
ax=fig.add_subplot(gs[1,:]); B=BM.sort_values("EPI").reset_index(drop=True)
for i,r in B.iterrows():
    ax.plot([i,i],[1,r.EPI],color=PG_COL[r.peer_group],lw=0.8)
for pg in sorted(B.peer_group.unique()):
    g=B[B.peer_group==pg]; ax.scatter(g.index,g.EPI,s=16,c=PG_COL[pg],marker=PG_MK[pg],edgecolor="black",lw=0.3,zorder=3,label=f"peer group {pg} (n = {len(g)})")
ax.axhline(1,color="black",lw=0.8); ax.axhline(1.05,color="#C00000",lw=0.8,ls="--")
n_hi=int((B.EPI>1.05).sum()); ax.text(len(B)-6,1.17,f"{n_hi} machines above\n1.05 flagged for review",ha="right",va="top",fontsize=7,color="#C00000")
ax.set_xlabel("Machines ranked by EPI"); ax.set_ylabel("EPI (–)"); ax.set_xlim(-2,len(B)+1)
ax.set_title("Fleet ranking: EPI rises with lubrication wear, not with duty"); ax.legend(ncol=4,fontsize=6.5,loc="upper left",columnspacing=0.8,handletextpad=0.2)
ax.set_ylim(0.86,1.27); panel_letter(ax,"c",dx=-0.085)
print(save(fig,"Figure_12_energy_benchmarking"))
# ================= Figure 13 =================
P=pickle.load(open("data/pareto_example_P1-M03.pkl","rb")); cand=P["cand"]; Y=P["Y"]; pm=P["pm"]; ok=P["ok"]; rec=P["rec"]; base=P["base"]; u0=P["u0"]
fig,axs=plt.subplots(1,2,figsize=(7.2,3.6),gridspec_kw=dict(width_ratios=[1.15,1]))
ax=axs[0]
ax.scatter(Y["parts"][~ok],Y["epp"][~ok],s=4,c="#CCCCCC",lw=0,label="violates output or quality limit")
sc=ax.scatter(Y["parts"][ok],Y["epp"][ok],s=6,c=1000*Y["db"][ok],cmap="viridis",lw=0,label="feasible candidate")
fp=ok&pm; ax.scatter(Y["parts"][fp],Y["epp"][fp],s=26,facecolor="none",edgecolor="black",lw=0.7,label="feasible Pareto point")
ax.scatter(base["parts"],base["epp"],marker="*",s=160,c="#E69F00",edgecolor="black",lw=0.6,zorder=4,label="habitual set-point")
j=np.where((cand==rec).all(1))[0][0]
ax.scatter(Y["parts"][j],Y["epp"][j],marker="D",s=60,c="#B5197A",edgecolor="black",lw=0.6,zorder=5,label="GCDT recommendation")
cb=fig.colorbar(sc,ax=ax,pad=0.02); cb.set_label("Predicted bearing wear ($\\times10^{-3}$ per day)")
ax.set_xlabel("Predicted output (parts per day)"); ax.set_ylabel("Predicted energy per part (kWh)"); ax.set_title("Machine P1-M03: 3000 candidate set-points")
ax.legend(fontsize=6.5,loc="upper right",markerscale=1.2,handletextpad=0.3)
panel_letter(ax,"a",dx=-0.2)
ax=axs[1]
sc2=ax.scatter(cand[:,0],cand[:,1],s=5,c=Y["epp"],cmap="cividis",lw=0)
ax.scatter(cand[fp,0],cand[fp,1],s=22,facecolor="none",edgecolor="black",lw=0.6)
ax.scatter(u0[0],u0[1],marker="*",s=150,c="#E69F00",edgecolor="black",lw=0.6,zorder=4)
ax.scatter(rec[0],rec[1],marker="D",s=55,c="#B5197A",edgecolor="black",lw=0.6,zorder=5)
ax.text(0.03,0.03,f"coolant set-point {u0[2]:.1f} → {rec[2]:.1f} °C",transform=ax.transAxes,fontsize=6.5,bbox=dict(fc="white",ec="#888888",lw=0.5,pad=2))
cb=fig.colorbar(sc2,ax=ax,pad=0.02); cb.set_label("Predicted energy per part (kWh)")
ax.set_xlabel("Spindle-speed factor $s$ (–)"); ax.set_ylabel("Feed factor $f$ (–)"); ax.set_title("Recommended move in set-point space")
panel_letter(ax,"b",dx=-0.22)
fig.tight_layout(); print(save(fig,"Figure_13_pareto_setpoint_optimisation"))
# ================= Figure 14 =================
V=pd.read_csv("optimisation_validation_by_plant.csv"); S=pd.read_csv("optimisation_summary.csv").set_index("scenario"); R=pd.read_csv("gcdt_recommended_setpoints.csv")
b=V[V.scenario.str.startswith("Baseline")].set_index("plant")
fig=plt.figure(figsize=(7.2,5.6)); gs=fig.add_gridspec(2,2,hspace=0.5,wspace=0.32)
ax=fig.add_subplot(gs[0,:]); PL=list(b.index); x=np.arange(len(PL)); w=0.38
for k,(sc_,col,h) in enumerate([("Local-twin optimisation","#8C8C8C","//"),("GCDT fleet optimisation","#B5197A","")]):
    v=V[V.scenario==sc_].set_index("plant").reindex(PL); ch=100*(v.epp/b.epp-1)
    ax.bar(x+(k-0.5)*w,ch,w*0.92,color=col,edgecolor="black",lw=0.5,hatch=h,label=sc_)
    for xi,c in zip(x,ch): ax.text(xi+(k-0.5)*w,c-0.25,f"{c:.1f}",ha="center",va="top",fontsize=6.5)
ax.axhline(0,color="black",lw=0.8); ax.set_xticks(x); ax.set_xticklabels(PL); ax.tick_params(axis="x",which="minor",bottom=False,top=False)
ax.set_ylabel("Change in energy per part (%)"); ax.set_ylim(-8.6,0.8); ax.legend(loc="lower center",fontsize=7,ncol=2)
ax.set_title("Re-simulated 365-day outcome: fleet surrogates save more energy in every plant"); panel_letter(ax,"a",dx=-0.085)
ax=fig.add_subplot(gs[1,0])
mets=[("epp_change_pct","Energy/part"),("parts_change_pct","Output"),("wear_change_pct","Bearing wear"),("defect_change_pct","Defect rate")]
y=np.arange(len(mets))
for k,(sc_,col,mk) in enumerate([("Local-twin optimisation","#8C8C8C","s"),("GCDT fleet optimisation","#B5197A","D")]):
    vals=[S.loc[sc_,m] for m,_ in mets]
    ax.scatter(vals,y+(k-0.5)*0.22,c=col,marker=mk,s=34,edgecolor="black",lw=0.5,zorder=3,label=sc_.split(" ")[0])
    for v,yy in zip(vals,y+(k-0.5)*0.22): ax.text(v+(0.6 if v>=0 else -0.6),yy,f"{v:+.1f}",va="center",ha="left" if v>=0 else "right",fontsize=6.5)
ax.axvline(0,color="black",lw=0.8); ax.set_yticks(y); ax.set_yticklabels([l for _,l in mets]); ax.minorticks_off()
ax.set_xlabel("Fleet change vs habitual set-points (%)"); ax.set_xlim(-17,19); ax.set_ylim(3.6,-0.6); ax.set_title("Fleet-level effect"); ax.legend(fontsize=6.5,loc="upper right")
panel_letter(ax,"b",dx=-0.3)
ax=fig.add_subplot(gs[1,1])
pc=100*(R.pred_epp/R.base_epp-1); rc=100*(R.real_epp/R.real_base_epp-1)
for p in sorted(R.plant.unique()):
    k=R.plant==p; ax.scatter(pc[k],rc[k],s=16,c=PLANT_COL[p],marker=PLANT_MK[p],edgecolor="black",lw=0.3,label=p)
lim=[min(pc.min(),rc.min())-0.5,max(pc.max(),rc.max())+0.5]; ax.plot(lim,lim,color="black",lw=0.8,ls="--"); ax.set_xlim(lim); ax.set_ylim(lim)
ax.text(0.04,0.95,f"r = {np.corrcoef(pc,rc)[0,1]:.2f}\nmean predicted {pc.mean():.1f} %\nmean realised {rc.mean():.1f} %",transform=ax.transAxes,va="top",fontsize=6.5)
ax.set_xlabel("Predicted change (%)"); ax.set_ylabel("Realised change (%)"); ax.set_title("Surrogate vs re-simulation, per machine")
ax.legend(ncol=2,fontsize=6,loc="lower right",columnspacing=0.4,handletextpad=0.1)
panel_letter(ax,"c",dx=-0.25)
print(save(fig,"Figure_14_optimisation_validation"))
