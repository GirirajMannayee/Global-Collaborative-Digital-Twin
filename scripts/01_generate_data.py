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
"""Step 1 - generate the synthetic fleet datasets (3 replicates) and save them as raw data."""
from gcdt.core import *
RAW = os.path.join(ROOT, "data", "raw"); os.makedirs(RAW, exist_ok=True)
PLANTS.assign(note="simulator input (Table 2)").to_csv(os.path.join(RAW, "plant_configuration.csv"), index=False)
for seed in ([0] if QUICK else [0, 1, 2]):
    F = make_fleet(1000 + seed)
    df, ev = simulate(F, days=730, seed=2000 + seed)          # all days incl. down days, raw sensors + hidden health states
    keep = ["machine","plant","day","up","hours","age","load","ambient","rh","speed","feed","coolant","vib","temp","temp_rise","align","power",
            "acoustic","lube","parts","defect","energy","label","wb","wt","wa","we","db","since_b","fail"]
    df[keep].round(5).to_csv(os.path.join(RAW, f"fleet_seed{seed}_machine_days.csv.gz"), index=False, compression="gzip")
    F.drop(columns=["city","country"], errors="ignore").round(5).to_csv(os.path.join(RAW, f"machine_configuration_seed{seed}.csv"), index=False)
    e = ev.copy()
    if len(e):
        e["machine"] = F.machine.values[e.mi]; e["plant"] = F.plant.values[e.mi]
        e["component"] = e.comp.map({0:"bearing",1:"cooling",2:"alignment",3:"lubrication"})
        W = np.vstack(e.pop("state").values); e[["W_bearing","W_cooling","W_alignment","W_lubrication"]] = W.round(4)
    e.to_csv(os.path.join(RAW, f"fleet_seed{seed}_events.csv"), index=False)
    print("seed", seed, "rows", len(df), "events", len(e))

# plant summary of replicate 0 (used by Figure 3 and Table 2 checks)
F0 = make_fleet(1000); d0, e0 = simulate(F0, days=730, seed=2000); d0 = d0[d0.up==1]
summ = d0.groupby("plant").agg(ambient=("ambient","mean"), rh=("rh","mean"), load=("load","mean"), age=("age","mean"),
        vib=("vib","mean"), energy_kwh_day=("energy","mean"), parts_day=("parts","mean"), fault_share=("label",lambda x:(x>0).mean()))
summ["epp"] = d0.groupby("plant").energy.sum()/d0.groupby("plant").parts.sum()
fl = e0[e0.kind=="failure"].mi.map(F0.plant).value_counts().reindex(summ.index).fillna(0)
summ["failures"] = fl; summ["fail_per_machine_year"] = fl/(16*2)
summ = summ.join(PLANTS.set_index("plant")[["city","country","lat","lon","dust","shifts","vib_off","temp_off","pow_scale","noise"]])
os.makedirs("data", exist_ok=True); summ.to_csv("data/plant_summary_seed0.csv"); print(summ.round(3).T)
