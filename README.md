# One Twin, Many Machines — Global Collaborative Digital Twin (GCDT) multi-plant case study

Code, synthetic data, figures, tables and Excel data pack for the article

> G. Mannayee, *One Twin, Many Machines: A Global Collaborative Digital Twin for Cross-Plant Diagnosis, Set-Point Optimisation and Automated Maintenance Logging — A Python-Based Multi-Plant Case Study* (manuscript submitted).

One logical digital twin serves 128 CNC machining-centre spindle units in eight plants (Location 1–8) that differ in climate, load, shift pattern, machine age, dust exposure and sensor calibration. The twin keeps a baseline-referenced, temporally filtered state for every machine and is compared with isolated, rule-based, centralised and federated alternatives for:

- fault diagnosis on unseen plants;
- remaining-useful-life prognosis and anomaly detection;
- energy benchmarking;
- set-point optimisation;
- closed-loop maintenance with automatically generated work-order logs;
- knowledge transfer through a shared solution library.

**All data are synthetic.** They come from the simulator in `src/gcdt/sim.py`, which uses fixed random seeds, so every number in the article can be regenerated.

## Repository structure

```
GCDT-Global-Collaborative-Digital-Twin/
├── README.md                  this file
├── LICENSE                    MIT licence (code)
├── DATA_LICENSE.md            CC BY 4.0 (data, figures, tables, workbooks)
├── CITATION.cff               citation metadata
├── requirements.txt           pip dependencies
├── environment.yml            conda environment
├── src/gcdt/
│   ├── sim.py                 fleet definition, gamma-process degradation, sensors, production
│   ├── core.py                machine-state filter, models A–E, FedAvg, metrics, data generation
│   └── figstyle.py            Origin-style plotting, schematic helpers
├── scripts/
│   ├── 01_generate_data.py                 raw datasets (3 replicates) + plant summary
│   ├── 02_diagnosis_lopo.py                leave-one-plant-out benchmark + statistics      (≈35 min)
│   ├── 03_prognosis_anomaly_learning.py    RUL, anomaly detection, importance, learning curve (≈20 min)
│   ├── 04_benchmark_optimisation.py        EPI benchmarking, Pareto set-points, re-simulation (≈3 min)
│   ├── 05_policies_log_knowledge.py        5 maintenance policies, work-order log, library, latency (≈1 min)
│   ├── 06_sensitivity.py                   site-shift / baseline-window / noise sensitivity  (≈30 min)
│   ├── 07_build_tables.py                  Tables 7–12 (CSV + Markdown)
│   ├── 08_supplementary.py                 Supplementary Tables S1–S8, Figures S1–S2
│   ├── 09_build_excel.py                   Excel datasheet + cost-evaluation workbook
│   ├── run_all.py                          runs everything in order
│   └── figures/                            one script per figure (Fig. 1–18, graphical abstract)
├── data/raw/                  generated datasets (CSV, gzip)
├── results/                   result CSVs, figures (600 dpi JPEG), tables, pickles
├── datasheets/                GCDT_Complete_Datasheet.xlsx, GCDT_Cost_Evaluation.xlsx
├── supplementary/             Supplementary_Material.docx, Tables S1–S8 (CSV), Figures S1–S2
├── manuscript/                manuscript, cover letter, highlights, integrity audit, graphical abstract
└── docs/                      supporting-data checklist, figure/table map, reproducibility notes
```

## Quick start

```bash
git clone <this repository URL>
cd GCDT-Global-Collaborative-Digital-Twin
python -m venv .venv && source .venv/bin/activate      # or: conda env create -f environment.yml
pip install -r requirements.txt

python scripts/run_all.py --skip-heavy   # regenerates data, steps 04-05, tables, figures and Excel (~10 min)
python scripts/run_all.py                # full reproduction including steps 02, 03, 06 (~1.5 h on 2 cores)
```

Set `OMP_NUM_THREADS` to the number of free CPU cores. Gradient-boosting fits slow down sharply when several processes compete for threads.

`GCDT_QUICK=1` (or `run_all.py --quick`) runs a smoke test with fewer seeds and folds. Its outputs overwrite `results/` and are **not** the published values, so use it only in a scratch copy.

## Where each article item comes from

| Article item | Script | Result file(s) |
|---|---|---|
| Fig. 1 architecture, Fig. 2 flowchart | `figures/fig01.py`, `figures/fig02.py` | schematic |
| Table 2, Fig. 3 fleet context | `01_generate_data.py`, `figures/fig03.py` | `data/raw/plant_configuration.csv`, `results/data/plant_summary_seed0.csv` |
| Fig. 4–6 heterogeneity, trajectories, site shift | `figures/fig04.py`–`fig06.py` | `data/raw/fleet_seed0_*.csv.gz` |
| Table 7, Table 8, Fig. 7–8 diagnosis | `02_diagnosis_lopo.py`, `figures/fig07_09.py` | `diagnosis_lopo_results.csv`, `diagnosis_summary.csv`, `statistical_tests.csv` |
| Fig. 9 learning curve, ablation, importance | `03_…py`, `02_…py` | `learning_curve.csv`, `permutation_importance.csv` |
| Table 9, Fig. 10 RUL prognosis | `03_…py`, `figures/fig10_11.py` | `rul_results.csv`, `data/rul_predictions_test.csv` |
| Fig. 11 anomaly detection | `03_…py` | `anomaly_results.csv`, `data/roc_pr_curves.pkl` |
| Fig. 12 energy benchmarking | `04_…py`, `figures/fig12_14.py` | `benchmarking_epi.csv` |
| Fig. 13–14, Table 10 set-point optimisation | `04_…py` | `gcdt_recommended_setpoints.csv`, `optimisation_*.csv` |
| Table 11, Fig. 15 maintenance policies | `05_…py`, `figures/fig15_17.py` | `maintenance_policy_results.csv`, `data/cumulative_maintenance_cost_kUSD.csv` |
| Table 12, Fig. 16 maintenance log, latency | `05_…py` | `gcdt_maintenance_log.csv`, `delivery_latency.csv` |
| Fig. 17 knowledge transfer | `05_…py` | `knowledge_transfer_episodes.csv`, `data/transfer_matrix_shared.csv` |
| Fig. 18 sensitivity | `06_sensitivity.py`, `figures/fig18.py` | `sensitivity_*.csv` |
| Cost analysis | `09_build_excel.py` | `datasheets/GCDT_Cost_Evaluation.xlsx` |

A complete map is in `docs/Figure_Table_Data_Map.md`.

## Excel data pack

- **`datasheets/GCDT_Complete_Datasheet.xlsx`** has more than 30 sheets:
  - README index and data dictionary
  - plant and machine configuration
  - the complete machine-day dataset of replicate 0 (93,440 rows)
  - every result table behind the figures and tables
  - the full maintenance log
  - sensitivity grids
- **`datasheets/GCDT_Cost_Evaluation.xlsx`** is a formula-driven cost model:
  - editable assumptions
  - cost per policy and cost per part
  - downtime-rate sensitivity
  - set-point energy and CO₂ savings
  - indicative ROI: payback, NPV and benefit-cost ratio

  All costs are illustrative assumptions; replace them with plant data.

## Licence and citation

- **Code:** MIT (`LICENSE`).
- **Data, figures, tables and workbooks:** CC BY 4.0 (`DATA_LICENSE.md`).
- **Citation:** see `CITATION.cff`.

Please cite the article when reusing any part of this repository.
