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
"""Step 9 - Excel data pack: complete datasheet workbook and formula-driven cost-evaluation workbook."""
import numpy as np, pandas as pd, pickle
from openpyxl import Workbook
from openpyxl.styles import Font, PatternFill, Alignment, Border, Side
from openpyxl.utils import get_column_letter
from openpyxl.comments import Comment
from openpyxl.chart import BarChart, Reference
from gcdt.sim import PLANTS
OUT = os.path.join(ROOT, "datasheets"); os.makedirs(OUT, exist_ok=True)
RAW = os.path.join(ROOT, "data", "raw")
F_ = "Arial"; HFILL = PatternFill("solid", fgColor="1F3A5F"); HFONT = Font(name=F_, bold=True, color="FFFFFF", size=10)
BODY = Font(name=F_, size=10); INP = Font(name=F_, size=10, color="0000FF"); YEL = PatternFill("solid", fgColor="FFFF00"); GRN = Font(name=F_, size=10, color="008000")
def sheet_from_df(wb, name, df, note=None, widths=None):
    ws = wb.create_sheet(name[:31]); r0 = 1
    if note:
        ws.cell(1, 1, note).font = Font(name=F_, italic=True, size=9, color="555555"); r0 = 3
    for j, c in enumerate(df.columns, 1):
        cell = ws.cell(r0, j, str(c)); cell.font = HFONT; cell.fill = HFILL; cell.alignment = Alignment(wrap_text=True, vertical="center")
    for i, row in enumerate(df.itertuples(index=False), r0 + 1):
        for j, v in enumerate(row, 1):
            if isinstance(v, (np.floating, float)) and np.isnan(v): v = None
            elif isinstance(v, np.generic): v = v.item()
            ws.cell(i, j, v)
    ws.freeze_panes = ws.cell(r0 + 1, 1)
    for j, c in enumerate(df.columns, 1):
        ws.column_dimensions[get_column_letter(j)].width = (widths or {}).get(c, max(10, min(42, len(str(c)) + 4)))
    return ws
# ============================ 1. complete datasheet ============================
wb = Workbook(); ws0 = wb.active; ws0.title = "README"
d0 = pd.read_csv(os.path.join(RAW, "fleet_seed0_machine_days.csv.gz"))
mc = pd.read_csv(os.path.join(RAW, "machine_configuration_seed0.csv")); ev = pd.read_csv(os.path.join(RAW, "fleet_seed0_events.csv"))
DD = pd.DataFrame([
 ("machine","–","machine identifier (plant-Mxx)","id"),("plant","–","plant P1–P8 (Location 1–8)","id"),("day","day","simulation day 0–729","time"),
 ("up","0/1","machine operating that day (0 = down for repair)","status"),("hours","h","operating hours that day","context"),("age","years","machine age","context"),
 ("load","–","spindle load factor","context"),("ambient","°C","ambient temperature","context"),("rh","%","relative humidity","context"),
 ("speed","–","spindle-speed factor s","set-point"),("feed","–","feed factor f","set-point"),("coolant","°C","coolant set-point c","set-point"),
 ("vib","mm/s","vibration velocity RMS","sensor"),("temp","°C","spindle temperature","sensor"),("temp_rise","°C","spindle temperature minus ambient","sensor"),
 ("align","µm","alignment error","sensor"),("power","kW","spindle power","sensor"),("acoustic","dB","acoustic emission index","sensor"),("lube","–","lubrication-flow index","sensor"),
 ("parts","parts/day","parts produced","production"),("defect","–","defect rate (fraction)","production"),("energy","kWh/day","electrical energy","production"),
 ("label","0–4","condition class: 0 healthy, 1 bearing, 2 thermal/cooling, 3 misalignment, 4 lubrication/energy","label"),
 ("wb, wt, wa, we","–","latent health indices of bearing, cooling, alignment, lubrication (warning 0.6, failure 1.0)","hidden state"),
 ("db","1/day","bearing wear increment that day","hidden state"),("since_b","day","days since last bearing service","maintenance log"),("fail","0/1","failure occurred that day","event")],
 columns=["Variable","Unit","Description","Group"])
SHEETS = [
 ("Data_Dictionary", DD, "Definitions of all variables in the fleet datasets.", "Section 4.2, Table 4", "01_generate_data.py"),
 ("Plant_Configuration", PLANTS.drop(columns=["city","country","lat","lon"]).assign(location=[f"Location {i}" for i in range(1,9)]), "Simulator inputs per plant (Table 2). Locations anonymised.", "Table 2", "src/gcdt/sim.py"),
 ("Simulation_Parameters", pd.DataFrame([("Plants x machines","8 x 16"),("Horizon (days)",730),("Replicates",3),("Gamma shape kappa",2),("Warning / failure level","0.6 / 1.0"),
   ("Corrective downtime (h)",48),("Baseline window B (days)",30),("Filter span / trend lag (days)","7 / 14"),("Local history T0 (days)",120),("RUL cap H (days)",120),
   ("Candidate set-points",3000),("Failure repair cost (USD)",9000),("Planned work-order cost (USD)",1800),("Downtime cost (USD/h)",350),("Energy price (USD/kWh)",0.12),
   ("Reuse threshold T*",0.25),("Resolution time new / reused (h, median)","16 / 3.5")],columns=["Parameter","Value"]), "Principal parameters (Table 3). Cost values are illustrative assumptions.", "Table 3", "scripts/*"),
 ("Plant_Summary_Seed0", pd.read_csv("data/plant_summary_seed0.csv").drop(columns=["city","country"],errors="ignore"), "Plant means, replicate 0, operating days.", "Fig. 3", "01_generate_data.py"),
 ("Machine_Configuration_Seed0", mc, "Machine-level random factors (quality factors q*, offsets, habitual set-points).", "Section 4.2", "01_generate_data.py"),
 ("Machine_Summary_Seed0", d0[d0.up==1].groupby(["plant","machine"]).agg(days=("day","count"),load=("load","mean"),ambient=("ambient","mean"),vib=("vib","mean"),
   temp_rise=("temp_rise","mean"),energy_kWh=("energy","sum"),parts=("parts","sum"),fault_day_share=("label",lambda x:(x>0).mean()),failures=("fail","sum")).reset_index().round(4),
   "Per-machine summary, replicate 0.", "Figs. 4–5", "01_generate_data.py"),
 ("Plant_Monthly_Seed0", d0[d0.up==1].assign(month=d0.day//30).groupby(["plant","month"])[["load","ambient","vib","temp_rise","power","energy","parts","defect"]].mean().reset_index().round(4),
   "Plant x month means, replicate 0.", "Figs. 3–4", "01_generate_data.py"),
 ("Fleet_Daily_Seed0", d0, "Complete machine-day dataset of replicate 0 (all 128 machines x 730 days). Replicates 1–2 are in data/raw as CSV.", "All of Sections 4–5", "01_generate_data.py"),
 ("Events_Seed0", ev, "Failures and opportunistic services in the historical record, replicate 0.", "Section 4.2", "01_generate_data.py"),
 ("Diagnosis_All_Folds", pd.read_csv("diagnosis_lopo_results.csv"), "Leave-one-plant-out results for every model, fold and replicate.", "Table 7, Figs. 7–8", "02_diagnosis_lopo.py"),
 ("Diagnosis_Summary", pd.read_csv("diagnosis_summary.csv",header=[0,1],index_col=0).pipe(lambda x: x.set_axis([f"{a}_{b}" for a,b in x.columns],axis=1)).reset_index().round(4), "Mean and SD over 24 folds.", "Table 7", "02_diagnosis_lopo.py"),
 ("Statistical_Tests", pd.read_csv("statistical_tests.csv").round(6), "Friedman and Wilcoxon–Holm tests on macro-F1.", "Table 8", "02_diagnosis_lopo.py"),
 ("Learning_Curve", pd.read_csv("learning_curve.csv").round(4), "Macro-F1 vs number of contributing plants.", "Fig. 9a", "03_prognosis_anomaly_learning.py"),
 ("Permutation_Importance", pd.read_csv("permutation_importance.csv").round(5), "Feature importance of the GCDT model (held-out P1).", "Fig. 9c", "03_prognosis_anomaly_learning.py"),
 ("RUL_Results", pd.read_csv("rul_results.csv").round(4), "Prognostic metrics.", "Table 9", "03_prognosis_anomaly_learning.py"),
 ("RUL_Predictions", pd.read_csv("data/rul_predictions_test.csv").round(3), "Test-period RUL predictions of three models.", "Fig. 10", "03_prognosis_anomaly_learning.py"),
 ("Anomaly_Results", pd.read_csv("anomaly_results.csv").round(5), "Isolation-forest anomaly detection.", "Fig. 11", "03_prognosis_anomaly_learning.py"),
 ("Energy_Benchmark_EPI", pd.read_csv("benchmarking_epi.csv").round(4), "Context-normalised energy performance index per machine.", "Fig. 12", "04_benchmark_optimisation.py"),
 ("Setpoint_Recommendations", pd.read_csv("gcdt_recommended_setpoints.csv").round(4), "Habitual and GCDT-recommended set-points with predicted and realised outcomes.", "Figs. 13–14", "04_benchmark_optimisation.py"),
 ("Optimisation_By_Plant", pd.read_csv("optimisation_validation_by_plant.csv").round(5), "365-day re-simulation by plant and scenario.", "Table 10, Fig. 14", "04_benchmark_optimisation.py"),
 ("Optimisation_Summary", pd.read_csv("optimisation_summary.csv").round(4), "Fleet-level re-simulation summary.", "Table 10", "04_benchmark_optimisation.py"),
 ("Policy_Results", pd.read_csv("maintenance_policy_results.csv").round(4), "Five maintenance policies over 730 days.", "Table 11, Fig. 15", "05_policies_log_knowledge.py"),
 ("Failures_By_Plant", pd.read_csv("failures_by_plant_policy.csv"), "Failures per plant and policy.", "Table S4", "05_policies_log_knowledge.py"),
 ("Cumulative_Cost", pd.read_csv("data/cumulative_maintenance_cost_kUSD.csv").round(3), "Cumulative maintenance and downtime cost (kUSD) by day.", "Fig. 15a", "05_policies_log_knowledge.py"),
 ("Maintenance_Log", pd.read_csv("gcdt_maintenance_log.csv"), "Complete automatically generated work-order log (GCDT predictive policy).", "Table 12, Fig. 16", "05_policies_log_knowledge.py"),
 ("Policy_Events", pd.read_csv("data/gcdt_policy_events.csv").drop(columns=["state"],errors="ignore"), "Failure and maintenance events under the GCDT policy.", "Section 5.7", "05_policies_log_knowledge.py"),
 ("Knowledge_Transfer", pd.read_csv("knowledge_transfer_episodes.csv").round(3), "Fault episodes replayed with isolated and shared libraries.", "Fig. 17a", "05_policies_log_knowledge.py"),
 ("Transfer_Matrix", pd.DataFrame(np.loadtxt("data/transfer_matrix_shared.csv",delimiter=",").astype(int),columns=[f"to P{i}" for i in range(1,9)]).assign(**{"from":[f"P{i}" for i in range(1,9)]}).pipe(lambda x: x[["from"]+[c for c in x if c!="from"]]), "Reused solutions, source plant -> target plant.", "Fig. 17b", "05_policies_log_knowledge.py"),
 ("Delivery_Latency", pd.read_csv("delivery_latency.csv").round(4), "Push / pull / hybrid delay per work order (h).", "Fig. 16c", "05_policies_log_knowledge.py"),
 ("Sensitivity_Shift_Window", pd.read_csv("sensitivity_shift_window.csv").round(4), "Macro-F1 vs site shift and baseline window.", "Fig. 18a-b", "06_sensitivity.py"),
 ("Sensitivity_Noise", pd.read_csv("sensitivity_noise.csv").round(4), "Macro-F1 vs sensor noise.", "Fig. 18c", "06_sensitivity.py"),
]
for name, df, note, item, script in SHEETS:
    sheet_from_df(wb, name, df, note); print("sheet", name, df.shape, flush=True)
ws0["A1"] = "GCDT multi-plant case study — complete datasheet"; ws0["A1"].font = Font(name=F_, bold=True, size=14)
ws0["A2"] = "All data are synthetic, generated by the Python simulator of this repository (fixed seeds). Each sheet lists its manuscript item and generating script."; ws0["A2"].font = BODY
for j, h in enumerate(["Sheet", "Content", "Manuscript item", "Generating script", "Rows"], 1):
    c = ws0.cell(4, j, h); c.font = HFONT; c.fill = HFILL
for i, (name, df, note, item, script) in enumerate(SHEETS, 5):
    c = ws0.cell(i, 1, name); c.hyperlink = f"#'{name[:31]}'!A1"; c.font = Font(name=F_, size=10, color="0563C1", underline="single")
    for j, v in enumerate([note, item, script, len(df)], 2): ws0.cell(i, j, v).font = BODY
for col, w in zip("ABCDE", [30, 80, 22, 34, 10]): ws0.column_dimensions[col].width = w
p1 = os.path.join(OUT, "GCDT_Complete_Datasheet.xlsx"); wb.save(p1); print("saved", p1)
# ============================ 2. cost evaluation (formula driven) ============================
PR = pd.read_csv("maintenance_policy_results.csv"); V = pd.read_csv("optimisation_validation_by_plant.csv")
wb = Workbook(); A = wb.active; A.title = "Assumptions"
A["A1"] = "GCDT cost evaluation — assumptions (edit blue cells; yellow = key levers)"; A["A1"].font = Font(name=F_, bold=True, size=13)
A["A2"] = "All cost values are illustrative scenario assumptions used in the manuscript (Table 3), not quotations. Replace them with plant data."; A["A2"].font = Font(name=F_, italic=True, size=9)
inputs = [("Failure repair cost (parts + labour)", 9000, "USD per failure", "C_fail"), ("Corrective downtime per failure", 48, "h", "h_fail"),
          ("Planned work-order cost", 1800, "USD per work order", "C_wo"), ("Planned downtime per work order", 6, "h", "h_wo"),
          ("Downtime cost (lost contribution)", 350, "USD per h", "C_hr"), ("Electricity price", 0.12, "USD per kWh", "C_kwh"),
          ("Simulated horizon", 730, "days", "days"), ("Machines in fleet", 128, "machines", "n_mach"),
          ("GCDT sensor + edge kit per machine", 2500, "USD per machine (one-off)", "inv_mach"), ("Platform integration (one-off)", 150000, "USD", "inv_fix"),
          ("Platform, data and analytics staff", 140000, "USD per year", "run_cost"), ("Discount rate", 0.08, "per year", "disc"), ("Evaluation period", 5, "years", "years")]
for j, h in enumerate(["Assumption", "Value", "Unit", "Name"], 1):
    c = A.cell(4, j, h); c.font = HFONT; c.fill = HFILL
REF = {}
for i, (lab, v, u, nm) in enumerate(inputs, 5):
    A.cell(i, 1, lab).font = BODY; c = A.cell(i, 2, v); c.font = INP
    if nm in ("C_fail", "C_wo", "C_hr", "C_kwh", "inv_mach", "inv_fix", "run_cost"): c.fill = YEL
    c.number_format = "0.0%" if nm == "disc" else ("#,##0.00" if nm == "C_kwh" else "#,##0")
    A.cell(i, 3, u).font = BODY; A.cell(i, 4, nm).font = BODY; REF[nm] = f"Assumptions!$B${i}"
A.cell(5, 2).comment = Comment("Assumed scenario value (manuscript Table 3).", "GCDT")
A.cell(13, 2).comment = Comment("Assumed: industrial vibration/temperature/power sensors + edge gateway per spindle; replace with vendor quote.", "GCDT")
for col, w in zip("ABCD", [42, 14, 26, 10]): A.column_dimensions[col].width = w
# simulation outputs (data, blue = hardcoded from simulation)
S = wb.create_sheet("Simulation_Outputs")
S["A1"] = "Outputs of the 730-day policy simulation (source: results/maintenance_policy_results.csv, script 05_policies_log_knowledge.py)"; S["A1"].font = Font(name=F_, italic=True, size=9)
hdr = ["Policy", "Failures", "Work orders", "Verified share of work orders", "Energy (MWh)", "Parts (thousand)", "CO2 (t)"]
for j, h in enumerate(hdr, 1):
    c = S.cell(3, j, h); c.font = HFONT; c.fill = HFILL; c.alignment = Alignment(wrap_text=True)
for i, r in enumerate(PR.itertuples(), 4):
    vals = [r.policy, int(r.failures), int(r.work_orders), (None if np.isnan(r.wo_verified_share) else float(r.wo_verified_share)), float(r.energy_MWh), float(r.parts_k), float(r.co2_t)]
    for j, v in enumerate(vals, 1):
        c = S.cell(i, j, v); c.font = INP if j > 1 else BODY
        c.number_format = {4: "0.0%", 5: "#,##0.0", 6: "#,##0.0", 7: "#,##0.0"}.get(j, "#,##0")
S.column_dimensions["A"].width = 40
for col in "BCDEFG": S.column_dimensions[col].width = 15
n = len(PR); last = 3 + n
# cost model
C = wb.create_sheet("Cost_Model")
C["A1"] = "Cost model per policy (all formulas; change Assumptions to update)"; C["A1"].font = Font(name=F_, bold=True, size=12)
ch = ["Policy", "Downtime (h)", "Corrective cost (kUSD)", "Planned maintenance cost (kUSD)", "Maintenance + downtime cost (kUSD)", "Energy cost (kUSD)",
      "Total cost (kUSD)", "Total cost per part (USD)", "Saving vs reactive (kUSD)", "Change in cost per part vs reactive", "CO2 per part (kg)"]
for j, h in enumerate(ch, 1):
    c = C.cell(3, j, h); c.font = HFONT; c.fill = HFILL; c.alignment = Alignment(wrap_text=True, vertical="center")
for k in range(n):
    i = 4 + k; s = 4 + k
    C.cell(i, 1, f"=Simulation_Outputs!A{s}").font = GRN
    C.cell(i, 2, f"=Simulation_Outputs!B{s}*{REF['h_fail']}+Simulation_Outputs!C{s}*{REF['h_wo']}")
    C.cell(i, 3, f"=Simulation_Outputs!B{s}*({REF['C_fail']}+{REF['h_fail']}*{REF['C_hr']})/1000")
    C.cell(i, 4, f"=Simulation_Outputs!C{s}*({REF['C_wo']}+{REF['h_wo']}*{REF['C_hr']})/1000")
    C.cell(i, 5, f"=C{i}+D{i}")
    C.cell(i, 6, f"=Simulation_Outputs!E{s}*1000*{REF['C_kwh']}/1000")
    C.cell(i, 7, f"=E{i}+F{i}")
    C.cell(i, 8, f"=IF(Simulation_Outputs!F{s}>0,G{i}*1000/(Simulation_Outputs!F{s}*1000),0)")
    C.cell(i, 9, f"=$G$4-G{i}")
    C.cell(i, 10, f"=IF($H$4>0,H{i}/$H$4-1,0)")
    C.cell(i, 11, f"=IF(Simulation_Outputs!F{s}>0,Simulation_Outputs!G{s}*1000/(Simulation_Outputs!F{s}*1000),0)")
    for j in range(2, 12):
        C.cell(i, j).font = BODY
        C.cell(i, j).number_format = {2: "#,##0", 8: "0.000", 10: "0.0%;(0.0%);-", 11: "0.000"}.get(j, "#,##0.0;(#,##0.0);-")
C.cell(4 + n + 1, 1, "Row 4 (reactive operation) is the reference for savings. Costs reproduce the manuscript's Table 11 with the default assumptions.").font = Font(name=F_, italic=True, size=9)
C.column_dimensions["A"].width = 40
for j in range(2, 12): C.column_dimensions[get_column_letter(j)].width = 15
ch_ = BarChart(); ch_.type = "bar"; ch_.title = "Total cost per part by policy (USD)"; ch_.y_axis.title = "USD per part"
ch_.add_data(Reference(C, min_col=8, min_row=3, max_row=3 + n), titles_from_data=True); ch_.set_categories(Reference(C, min_col=1, min_row=4, max_row=3 + n))
ch_.roundedCorners = False; ch_.legend = None; ch_.x_axis.delete = False; ch_.y_axis.delete = False; ch_.title.overlay = False; ch_.y_axis.title.overlay = False
ch_.height = 8; ch_.width = 18; C.add_chart(ch_, f"A{n + 8}")
# downtime-rate sensitivity
D = wb.create_sheet("Downtime_Sensitivity")
D["A1"] = "Total cost per part (USD) when the downtime cost rate is scaled"; D["A1"].font = Font(name=F_, bold=True, size=12)
D["A3"] = "Policy"; D["A3"].font = HFONT; D["A3"].fill = HFILL
mults = [0.5, 1.0, 1.5, 2.0, 3.0]
for j, m in enumerate(mults, 2):
    c = D.cell(2, j, m); c.font = INP; c.number_format = '0.0"x"'
    c2 = D.cell(3, j, f'="USD/h = "&TEXT({get_column_letter(j)}2*{REF["C_hr"]},"#,##0")'); c2.font = HFONT; c2.fill = HFILL
D["A2"] = "Multiplier of downtime cost rate"; D["A2"].font = BODY
for k in range(n):
    i = 4 + k; s = 4 + k
    D.cell(i, 1, f"=Simulation_Outputs!A{s}").font = GRN
    for j in range(2, 2 + len(mults)):
        L = get_column_letter(j)
        f = (f"=IF(Simulation_Outputs!F{s}>0,(Simulation_Outputs!B{s}*({REF['C_fail']}+{REF['h_fail']}*{REF['C_hr']}*{L}$2)"
             f"+Simulation_Outputs!C{s}*({REF['C_wo']}+{REF['h_wo']}*{REF['C_hr']}*{L}$2)+Simulation_Outputs!E{s}*1000*{REF['C_kwh']})/(Simulation_Outputs!F{s}*1000),0)")
        c = D.cell(i, j, f); c.number_format = "0.000"; c.font = BODY
D.column_dimensions["A"].width = 40
for j in range(2, 2 + len(mults)): D.column_dimensions[get_column_letter(j)].width = 16
# set-point economics
E = wb.create_sheet("Setpoint_Economics")
E["A1"] = "Annual value of GCDT set-point advice (365-day re-simulation; source: results/optimisation_validation_by_plant.csv)"; E["A1"].font = Font(name=F_, bold=True, size=12)
eh = ["Plant", "Baseline energy per part (kWh)", "GCDT energy per part (kWh)", "GCDT parts per year", "Grid emission factor (kg CO2/kWh)",
      "Energy saved at GCDT output (MWh/yr)", "Energy cost saved (kUSD/yr)", "CO2 avoided (t/yr)"]
for j, h in enumerate(eh, 1):
    c = E.cell(3, j, h); c.font = HFONT; c.fill = HFILL; c.alignment = Alignment(wrap_text=True, vertical="center")
b = V[V.scenario.str.startswith("Baseline")].set_index("plant"); G = V[V.scenario.str.startswith("GCDT")].set_index("plant"); EF = PLANTS.set_index("plant").ef
for k, p in enumerate(b.index):
    i = 4 + k
    E.cell(i, 1, p).font = BODY
    for j, v in [(2, float(b.loc[p, "epp"])), (3, float(G.loc[p, "epp"])), (4, float(G.loc[p, "parts"])), (5, float(EF[p]))]:
        c = E.cell(i, j, v); c.font = INP; c.number_format = "#,##0" if j == 4 else "0.000"
    E.cell(i, 6, f"=(B{i}-C{i})*D{i}/1000").number_format = "#,##0.0"
    E.cell(i, 7, f"=F{i}*1000*{REF['C_kwh']}/1000").number_format = "#,##0.0"
    E.cell(i, 8, f"=F{i}*E{i}").number_format = "#,##0.0"
t = 4 + len(b)
E.cell(t, 1, "Fleet total").font = Font(name=F_, bold=True)
for j in (4, 6, 7, 8):
    L = get_column_letter(j); E.cell(t, j, f"=SUM({L}4:{L}{t-1})").number_format = "#,##0.0"
E.cell(t + 2, 1, "Emission factors are assumed indicative grid values per plant (simulator input). Energy saved = (baseline − GCDT energy per part) × GCDT output.").font = Font(name=F_, italic=True, size=9)
E.column_dimensions["A"].width = 14
for j in range(2, 9): E.column_dimensions[get_column_letter(j)].width = 17
# ROI
R_ = wb.create_sheet("ROI")
R_["A1"] = "Indicative return on a GCDT deployment (fleet of the case study)"; R_["A1"].font = Font(name=F_, bold=True, size=12)
GC = 4 + int(np.where(PR.policy.values == "GCDT predictive + optimised set-points")[0][0])
rows = [("Annual maintenance + downtime saving vs reactive (kUSD/yr)", f"=(Cost_Model!E4-Cost_Model!E{GC})*365/{REF['days']}", "#,##0.0"),
        ("Annual energy-cost saving from set-points (kUSD/yr)", f"=Setpoint_Economics!G{t}", "#,##0.0"),
        ("Gross annual benefit (kUSD/yr)", "=B3+B4", "#,##0.0"),
        ("Annual running cost of the GCDT (kUSD/yr)", f"={REF['run_cost']}/1000", "#,##0.0"),
        ("Net annual benefit (kUSD/yr)", "=B5-B6", "#,##0.0"),
        ("One-off investment (kUSD)", f"=({REF['n_mach']}*{REF['inv_mach']}+{REF['inv_fix']})/1000", "#,##0.0"),
        ("Simple payback (years)", "=IF(B7>0,B8/B7,\"no payback\")", "0.00"),
        ("Net present value over evaluation period (kUSD)", f"=PV({REF['disc']},{REF['years']},-B7)-B8", "#,##0.0;(#,##0.0)"),
        ("Benefit-cost ratio (PV benefits / investment)", "=IF(B8>0,(B10+B8)/B8,0)", "0.00")]
for i, (lab, f, fmt) in enumerate(rows, 3):
    R_.cell(i, 1, lab).font = BODY; c = R_.cell(i, 2, f); c.number_format = fmt; c.font = BODY
R_.cell(13, 1, "NPV discounts the net annual benefit over the evaluation period set in Assumptions. Benefits exclude higher output and avoided quality losses; savings come from the simulated fleet and are illustrative.").font = Font(name=F_, italic=True, size=9)
R_.column_dimensions["A"].width = 58; R_.column_dimensions["B"].width = 18
# README
Rd = wb.create_sheet("README", 0)
for i, line in enumerate(["GCDT cost evaluation workbook", "", "Sheets:", "  Assumptions – editable cost and investment inputs (blue text; yellow = key levers).",
    "  Simulation_Outputs – failures, work orders, energy, output and CO2 per policy from the 730-day simulation (hardcoded data, blue).",
    "  Cost_Model – corrective, planned, downtime, energy and total costs per policy; cost per part and savings (formulas).",
    "  Downtime_Sensitivity – cost per part when the downtime cost rate is scaled (formulas).",
    "  Setpoint_Economics – annual energy, cost and CO2 savings of GCDT set-point advice by plant (formulas).",
    "  ROI – indicative payback, NPV and benefit-cost ratio of a GCDT deployment (formulas).",
    "", "Colour code: blue = input or data; black = formula; green = link to another sheet.",
    "All monetary values are illustrative assumptions; all physical quantities come from the synthetic simulation."], 1):
    c = Rd.cell(i, 1, line); c.font = Font(name=F_, bold=(i == 1), size=13 if i == 1 else 10)
Rd.column_dimensions["A"].width = 120
p2 = os.path.join(OUT, "GCDT_Cost_Evaluation.xlsx"); wb.save(p2); print("saved", p2)
