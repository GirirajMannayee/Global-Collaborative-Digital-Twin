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
"""Step 8 - supplementary tables (S1-S8) and supplementary figures (S1-S2)."""
import pickle, numpy as np, pandas as pd
from sklearn.metrics import f1_score
from gcdt.figstyle import *; origin_style()
os.makedirs("supplementary", exist_ok=True)
RES=pd.read_csv("diagnosis_lopo_results.csv"); PRED=pickle.load(open("data/diagnosis_predictions.pkl","rb"))
M=["A","B","C","D","E","E_nofilter","E_federated"]; CL=["Healthy","Bearing wear","Thermal/cooling","Misalignment","Lubrication/energy"]
S1=RES.pivot_table(index="plant",columns="model",values="f1m",aggfunc="mean")[M].round(3); S1.to_csv("supplementary/Table_S1_macroF1_by_plant_and_model.csv")
rows=[]
for m in M:
    for (s,p),(y,P) in PRED.items():
        f=f1_score(y,P[m],average=None,labels=range(5),zero_division=0); rows.append(dict(model=m,seed=s,plant=p,**{c:v for c,v in zip(CL,f)}))
S2=pd.DataFrame(rows).groupby("model")[CL].mean().reindex(M).round(3); S2.to_csv("supplementary/Table_S2_classwise_F1_by_model.csv")
RES.to_csv("supplementary/Table_S3_diagnosis_all_folds.csv",index=False)
pd.read_csv("failures_by_plant_policy.csv").to_csv("supplementary/Table_S4_failures_by_plant_and_policy.csv",index=False)
SP=pd.read_csv("gcdt_recommended_setpoints.csv")
SP.groupby("plant")[["s0","speed","f0","feed","c0","coolant"]].mean().round(3).rename(columns={"s0":"habitual speed","speed":"GCDT speed","f0":"habitual feed","feed":"GCDT feed","c0":"habitual coolant (C)","coolant":"GCDT coolant (C)"}).to_csv("supplementary/Table_S5_setpoints_by_plant.csv")
TM=np.loadtxt("data/transfer_matrix_shared.csv",delimiter=","); PL=[f"P{i}" for i in range(1,9)]
pd.DataFrame(TM.astype(int),index=[f"from {p}" for p in PL],columns=[f"to {p}" for p in PL]).to_csv("supplementary/Table_S6_knowledge_transfer_matrix.csv")
pd.read_csv("sensitivity_shift_window.csv").to_csv("supplementary/Table_S7_sensitivity_shift_window.csv",index=False)
pd.read_csv("gcdt_maintenance_log.csv").to_csv("supplementary/Table_S8_full_maintenance_log.csv",index=False)
print(S1.to_string()); print(S2.to_string())
fig,ax=plt.subplots(figsize=(7.2,3.6))
im=ax.imshow(S1.T.values,cmap="viridis",aspect="auto")
for i in range(S1.shape[1]):
    for j in range(S1.shape[0]):
        v=S1.T.values[i,j]; ax.text(j,i,f"{v:.2f}",ha="center",va="center",fontsize=6.5,color="white" if v<0.5 else "black")
ax.set_xticks(range(S1.shape[0])); ax.set_xticklabels(S1.index); ax.set_yticks(range(len(M))); ax.set_yticklabels(["A: Independent","B: Thresholds","C: Pooled raw","D: FedAvg raw","E: GCDT","E: no filter","E: FedAvg"]); ax.minorticks_off(); ax.tick_params(top=False,right=False)
ax.set_xlabel("Held-out plant"); ax.set_title("Mean macro-F1 by held-out plant and model (3 replicates)")
cb=fig.colorbar(im,ax=ax,pad=0.02); cb.set_label("Macro-F1"); print(save(fig,"Figure_S1_macroF1_by_plant"))
fig,ax=plt.subplots(figsize=(7.2,3.4)); x=np.arange(5); w=0.12; cols=["#8C8C8C","#E69F00","#56B4E9","#009E73","#B5197A","#E7A9CF","#6A3D9A"]
for k,m in enumerate(M): ax.bar(x+(k-3)*w,S2.loc[m].values,w*0.95,color=cols[k],edgecolor="black",lw=0.4,label=m)
ax.set_xticks(x); ax.set_xticklabels(CL); ax.tick_params(axis="x",which="minor",bottom=False,top=False); ax.set_ylabel("Class-wise F1 (mean of 24 folds)"); ax.set_ylim(0,1.05)
ax.set_title("Class-wise F1 of the diagnostic models"); ax.legend(ncol=7,fontsize=6.5,loc="upper center",bbox_to_anchor=(0.5,-0.13),columnspacing=0.8)
print(save(fig,"Figure_S2_classwise_F1"))
