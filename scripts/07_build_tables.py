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
"""Step 7 - result tables 7-12 of the manuscript as CSV and Markdown (values read from the result files)."""
import pandas as pd, numpy as np
from scipy import stats
os.makedirs("tables", exist_ok=True)
RES=pd.read_csv("diagnosis_lopo_results.csv")
LAB={"A":"A: Independent twins","B":"B: Fleet thresholds","C":"C: Centralised pooled","D":"D: Federated (FedAvg)","E":"E: GCDT (proposed)","E_nofilter":"E without temporal filter (ablation)","E_federated":"E trained by FedAvg (ablation)"}
def save(name, df):
    df.to_csv(f"tables/{name}.csv", index=False)
    md="| "+" | ".join(df.columns)+" |\n|"+"---|"*len(df.columns)+"\n"+"\n".join("| "+" | ".join(map(str,r))+" |" for r in df.values)
    open(f"tables/{name}.md","w").write(md); print(md, "\n")
T7=pd.DataFrame([{ "Model":LAB[m], "Accuracy (mean ± SD)":f"{g.acc.mean():.3f} ± {g.acc.std():.3f}", "Macro-F1 (mean ± SD)":f"{g.f1m.mean():.3f} ± {g.f1m.std():.3f}",
    "Fault recall (%)":f"{100*g.fault_recall.mean():.1f}", "False-alarm rate (%)":f"{100*g.false_alarm_rate.mean():.1f}", "Wrong-class fault days per fold":f"{g.wrong_class.mean():.0f}"}
    for m in LAB if len(g:=RES[RES.model==m])])
save("Table_7_diagnostic_performance", T7)
piv=RES.pivot_table(index=["seed","plant"],columns="model",values="f1m"); ST=pd.read_csv("statistical_tests.csv"); rows=[]
for _,r in ST.iterrows(): rows.append(dict(Comparison=r.comparison, **{"Mean difference":f"{r.mean_diff:+.3f}","Folds won by E":f"{int(r.wins)}/24","Wilcoxon W":f"{r.W:.0f}","p (Holm-adjusted)":f"{r.p_holm:.2g}","Rank-biserial r":f"{r.rank_biserial:+.2f}"}))
for a in ["E_nofilter","E_federated"]:
    d=piv["E"]-piv[a]; w=stats.wilcoxon(piv["E"],piv[a]); n=len(d); rk=stats.rankdata(np.abs(d)); rb=(rk[d>0].sum()-rk[d<0].sum())/(n*(n+1)/2)
    rows.append({"Comparison":f"E vs {LAB[a].split(' (')[0]}","Mean difference":f"{d.mean():+.3f}","Folds won by E":f"{int((d>0).sum())}/24","Wilcoxon W":f"{w.statistic:.0f}","p (Holm-adjusted)":f"{w.pvalue:.2g} (unadjusted)","Rank-biserial r":f"{rb:+.2f}"})
save("Table_8_statistical_tests", pd.DataFrame(rows))
R=pd.read_csv("rul_results.csv")
save("Table_9_RUL_prognosis", pd.DataFrame([{"Prognostic model":r.model,"RMSE (days)":f"{r.rmse:.1f}","MAE (days)":f"{r.mae:.1f}","R2":f"{r.r2:.2f}","Mean PHM score":f"{r.phm:.0f}","Failures warned >= 7 d ahead (%)":f"{100*r.share_warned_7d:.0f}"} for _,r in R.iterrows()]))
V=pd.read_csv("optimisation_validation_by_plant.csv"); b=V[V.scenario.str.startswith("Baseline")].set_index("plant"); L=V[V.scenario.str.startswith("Local")].set_index("plant"); G=V[V.scenario.str.startswith("GCDT")].set_index("plant")
rows=[{"Plant":p,"Baseline energy per part (kWh)":f"{b.loc[p,'epp']:.3f}","Local-twin change in energy per part (%)":f"{100*(L.loc[p,'epp']/b.loc[p,'epp']-1):+.1f}",
       "GCDT change in energy per part (%)":f"{100*(G.loc[p,'epp']/b.loc[p,'epp']-1):+.1f}","GCDT change in output (%)":f"{100*(G.loc[p,'parts']/b.loc[p,'parts']-1):+.1f}",
       "GCDT change in bearing wear rate (%)":f"{100*(G.loc[p,'db']/b.loc[p,'db']-1):+.1f}"} for p in b.index]
Sm=pd.read_csv("optimisation_summary.csv").set_index("scenario")
rows.append({"Plant":"Fleet","Baseline energy per part (kWh)":f"{Sm.loc['Baseline (habitual set-points)','epp']:.3f}","Local-twin change in energy per part (%)":f"{Sm.loc['Local-twin optimisation','epp_change_pct']:+.1f}",
             "GCDT change in energy per part (%)":f"{Sm.loc['GCDT fleet optimisation','epp_change_pct']:+.1f}","GCDT change in output (%)":f"{Sm.loc['GCDT fleet optimisation','parts_change_pct']:+.1f}","GCDT change in bearing wear rate (%)":f"{Sm.loc['GCDT fleet optimisation','wear_change_pct']:+.1f}"})
save("Table_10_setpoint_optimisation", pd.DataFrame(rows))
PR=pd.read_csv("maintenance_policy_results.csv")
save("Table_11_maintenance_policies", pd.DataFrame([{"Policy":r.policy,"Failures":int(r.failures),"Work orders (verified %)":f"{int(r.work_orders)} ({'–' if np.isnan(r.wo_verified_share) else f'{100*r.wo_verified_share:.1f}'})",
    "Downtime (h)":int(r.downtime_h),"Maintenance and downtime cost (kUSD)":f"{r.maint_cost_kUSD:.0f}","Total cost per part incl. energy (USD)":f"{1000*r.total_cost_kUSD/(1000*r.parts_k):.3f}"} for _,r in PR.iterrows()]))
LOG=pd.read_csv("gcdt_maintenance_log.csv")
pick=pd.concat([LOG[(LOG.verified)&(LOG.diagnosis==d)].sample(2,random_state=1) for d in sorted(LOG.diagnosis.unique())]+[LOG[~LOG.verified].sample(2,random_state=1)]).sort_values("wo_day")
save("Table_12_maintenance_log_sample", pd.DataFrame([{"Work order":r.wo_id,"Day detected -> executed":f"{r.detect_day} -> {r.wo_day}","Machine":r.machine,"Diagnosis (confidence)":f"{r.diagnosis} ({r.confidence:.2f})",
    "Channel / priority":f"{r.channel} / {r.priority}","Action and inspection outcome":f"{r.action.split(';')[0]}; {'verified' if r.verified else 'not verified'} (index {r.true_index:.3f})"} for _,r in pick.iterrows()]))
