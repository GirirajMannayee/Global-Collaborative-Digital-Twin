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
PR=pd.read_csv("maintenance_policy_results.csv"); CUM=pd.read_csv("data/cumulative_maintenance_cost_kUSD.csv",index_col=0)
POLC={"Reactive (run-to-failure)":("#5F5F5F","o","Reactive"),"Time-based preventive (150 d)":("#E69F00","^","Time-based (150 d)"),"Local-twin CBM":("#56B4E9","s","Local-twin CBM"),
      "GCDT predictive":("#B5197A","D","GCDT predictive"),"GCDT predictive + optimised set-points":("#009E73","*","GCDT + set-points")}
PR["cost_per_part_USD"]=1000*PR.total_cost_kUSD/(1000*PR.parts_k)
print(PR[["policy","failures","work_orders","downtime_h","maint_cost_kUSD","total_cost_kUSD","cost_per_part_USD","epp","wo_verified_share"]].round(4).to_string())
# ================= Figure 15 =================
fig=plt.figure(figsize=(7.2,3.7)); gs=fig.add_gridspec(1,2,width_ratios=[1.25,1],wspace=0.35)
ax=fig.add_subplot(gs[0])
for k,(c,mk,lab) in POLC.items():
    y=CUM[k].values; ax.plot(np.arange(len(y)),y,color=c,lw=1.5); ax.plot(np.arange(0,len(y),73),y[::73],ls="none",marker=mk,color=c,mec="black",mew=0.4,ms=6 if mk!="*" else 9,label=lab)
ax.set_xlabel("Day of the 730-day horizon"); ax.set_ylabel("Cumulative maintenance and downtime cost (kUSD)"); ax.set_xlim(0,730)
ax.set_title("GCDT policies accumulate the least cost"); ax.legend(fontsize=6.5,loc="upper left"); panel_letter(ax,"a",dx=-0.17)
ax=fig.add_subplot(gs[1],projection="polar")
mets=[("failures","Failures"),("downtime_h","Downtime"),("maint_cost_kUSD","Maint. cost"),("epp","Energy/part"),("work_orders","Work orders")]
ang=np.linspace(0,2*np.pi,len(mets),endpoint=False); ang=np.r_[ang,ang[0]]
for k,(c,mk,lab) in POLC.items():
    r=PR.set_index("policy").loc[k]; vals=[]
    for m,_ in mets:
        col=PR[m]; vals.append(1-(r[m]-col.min())/(col.max()-col.min()+1e-12))
    vals=np.r_[vals,vals[0]]
    ax.plot(ang,vals,color=c,lw=1.3,marker=mk,ms=4 if mk!="*" else 7,mec="black",mew=0.3); ax.fill(ang,vals,color=c,alpha=0.07)
ax.set_xticks(ang[:-1]); ax.set_xticklabels([l for _,l in mets],fontsize=7); ax.set_yticks([0.25,0.5,0.75,1]); ax.set_yticklabels(["","","",""]); ax.set_ylim(0,1.05)
ax.tick_params(axis="x",pad=6); ax.grid(color="#BBBBBB",lw=0.5)
ax.set_title("Outer ring = best in class (min–max scaled)",fontsize=8,pad=14); panel_letter(ax,"b",dx=-0.18,dy=1.08)
print(save(fig,"Figure_15_maintenance_policies"))
# ================= Figure 16 =================
LOG=pd.read_csv("gcdt_maintenance_log.csv"); LAT=pd.read_csv("delivery_latency.csv")
DCOL={"Bearing wear":("#0072B2","o"),"Thermal/cooling":("#D55E00","s"),"Misalignment":("#009E73","^"),"Lubrication/energy":("#CC79A7","D")}
fig=plt.figure(figsize=(7.2,6.6)); gs=fig.add_gridspec(2,2,height_ratios=[1.35,1],hspace=0.66,wspace=0.32)
ax=fig.add_subplot(gs[0,:])
sel=LOG[LOG.plant.isin(["P1","P2","P7"])].copy()
order={m:i for i,m in enumerate(sorted(sel.machine.unique(),key=lambda s:(s[:2],int(s.split("M")[1]))))}
for dg,(c,mk) in DCOL.items():
    for ch,fc in [("push",c),("pull","white")]:
        g=sel[(sel.diagnosis==dg)&(sel.channel==ch)]
        ax.scatter(g.wo_day,g.machine.map(order),s=18,marker=mk,facecolor=fc,edgecolor=c,lw=0.9,label=f"{dg} ({ch})")
bad=sel[~sel.verified]; ax.scatter(bad.wo_day,bad.machine.map(order),s=55,marker="x",color="black",lw=0.6,label="not verified on inspection")
ax.set_yticks(range(len(order))); ax.set_yticklabels([m if int(m.split("M")[1])%4==1 else "" for m in order],fontsize=6.5); ax.minorticks_off()
for p in ["P1","P2","P7"]:
    ix=[order[m] for m in order if m.startswith(p)]; ax.axhspan(min(ix)-0.5,max(ix)+0.5,color="#F2F2F2" if p!="P2" else "white",zorder=0)
ax.set_xlim(-5,735); ax.set_ylim(-1,len(order)); ax.invert_yaxis(); ax.set_xlabel("Day"); ax.set_ylabel("Machine (P1, P2, P7)")
ax.set_title("Automatically logged work orders: filled = pushed, open = pulled")
ax.legend(ncol=3,fontsize=6.2,loc="upper center",bbox_to_anchor=(0.5,-0.13),columnspacing=0.8,handletextpad=0.2)
panel_letter(ax,"a",dx=-0.075)
ax=fig.add_subplot(gs[1,0])
LOG["month"]=LOG.wo_day//30
pv=LOG.pivot_table(index="month",columns="priority",values="wo_id",aggfunc="count").fillna(0)
bot=np.zeros(len(pv))
for pr_,c,h in [("P1-urgent","#C00000",""),("P2-planned","#E69F00","//"),("P3-review","#56B4E9","..")]:
    if pr_ in pv: ax.bar(pv.index,pv[pr_],bottom=bot,color=c,edgecolor="black",lw=0.4,hatch=h,label=pr_); bot+=pv[pr_].values
ax.set_xlabel("Month of horizon"); ax.set_ylabel("Work orders per month"); ax.set_title(f"{len(LOG)} work orders, {100*LOG.verified.mean():.1f} % verified"); ax.legend(fontsize=6.5)
panel_letter(ax,"b",dx=-0.2)
ax=fig.add_subplot(gs[1,1])
for k,(c,ls,lab) in {"push_h":("#B5197A","-","push"),"pull_h":("#8C8C8C","--","pull (next shift)"),"hybrid_h":("#0072B2",":","hybrid")}.items():
    v=np.sort(60*LAT[k].values); ax.plot(v,np.arange(1,len(v)+1)/len(v),color=c,ls=ls,lw=1.6,label=f"{lab}, median {np.median(v):.0f} min")
ax.set_xscale("log"); ax.set_xlabel("Event-to-acknowledgement delay (min)"); ax.set_ylabel("Cumulative share of work orders"); ax.set_title("Delivery latency (scenario model)")
ax.set_xlim(1,2000)
ax.set_xticks([1,10,60,600]); ax.set_xticklabels(["1","10","60","600"]); ax.legend(fontsize=6.5,loc="lower right"); ax.set_ylim(0,1.02)
panel_letter(ax,"c",dx=-0.2)
print(save(fig,"Figure_16_maintenance_log_and_delivery"))
# ================= Figure 17 =================
KT=pd.read_csv("knowledge_transfer_episodes.csv"); TM=np.loadtxt("data/transfer_matrix_shared.csv",delimiter=",")
fig,axs=plt.subplots(1,2,figsize=(7.2,3.5),gridspec_kw=dict(width_ratios=[1.2,1]))
ax=axs[0]
for mode,(c,ls) in {"Isolated plant libraries":("#8C8C8C","--"),"Shared GCDT library":("#B5197A","-")}.items():
    g=KT[KT["mode"]==mode].reset_index(drop=True)
    ax.plot(np.arange(1,len(g)+1),g.ttr_h.cumsum(),color=c,ls=ls,lw=1.6,label=f"{mode}: {g.ttr_h.sum():.0f} h, {(~g.reused).sum()} new investigations")
ax.set_xlabel("Fault episode (chronological)"); ax.set_ylabel("Cumulative resolution time (h)"); ax.set_title("A shared library resolves recurring faults faster")
ax.legend(fontsize=6.5,loc="upper left"); panel_letter(ax,"a",dx=-0.18)
ax=axs[1]; PL=[f"P{i}" for i in range(1,9)]
im=ax.imshow(TM,cmap="PuRd")
for i in range(8):
    for j in range(8):
        if TM[i,j]>0: ax.text(j,i,f"{int(TM[i,j])}",ha="center",va="center",fontsize=6.5,color="white" if TM[i,j]>35 else "black")
ax.set_xticks(range(8)); ax.set_yticks(range(8)); ax.set_xticklabels(PL); ax.set_yticklabels(PL); ax.minorticks_off(); ax.tick_params(top=False,right=False)
ax.set_xlabel("Target plant (fault)"); ax.set_ylabel("Source plant (verified fix)"); ax.set_title(f"{int(TM.sum()-np.trace(TM))} of {int(TM.sum())} reuses crossed plants")
cb=fig.colorbar(im,ax=ax,pad=0.03,shrink=0.85); cb.set_label("Reused solutions")
panel_letter(ax,"b",dx=-0.22)
fig.tight_layout(); print(save(fig,"Figure_17_knowledge_transfer"))
