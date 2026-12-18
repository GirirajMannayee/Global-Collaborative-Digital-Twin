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
"""Run the complete pipeline. Usage: python scripts/run_all.py [--quick] [--skip-heavy]
--quick       smoke test with reduced seeds/folds (outputs NOT valid for the paper; use a copy of the repository)
--skip-heavy  skip the long steps 02, 03 and 06 (about 1-1.5 h on 2 CPU cores) and reuse their shipped results"""
import subprocess, time
args = sys.argv[1:]; env = dict(os.environ)
if "--quick" in args: env["GCDT_QUICK"] = "1"
S = os.path.join(ROOT, "scripts"); FIG = os.path.join(S, "figures")
steps = ["01_generate_data.py", "02_diagnosis_lopo.py", "03_prognosis_anomaly_learning.py", "04_benchmark_optimisation.py",
         "05_policies_log_knowledge.py", "06_sensitivity.py", "07_build_tables.py"]
heavy = {"02_diagnosis_lopo.py", "03_prognosis_anomaly_learning.py", "06_sensitivity.py"}
for s in steps:
    if "--skip-heavy" in args and s in heavy: print("skip", s); continue
    t = time.time(); print("==>", s, flush=True); subprocess.run([sys.executable, os.path.join(S, s)], check=True, env=env); print(f"    done in {time.time()-t:.0f} s")
for f in sorted(os.listdir(FIG)):
    if f.endswith(".py"): print("==> figure", f, flush=True); subprocess.run([sys.executable, os.path.join(FIG, f)], check=True, env=env)
for s in ["08_supplementary.py", "09_build_excel.py", "10_supplementary_docx.py"]:
    print("==>", s, flush=True); subprocess.run([sys.executable, os.path.join(S, s)], check=True, env=env)
print("All steps finished. Outputs are in results/ and datasheets/.")
