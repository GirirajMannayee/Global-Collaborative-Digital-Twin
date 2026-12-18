# Supporting data index — GCDT multi-plant case study

This index lists every item of supporting data that the manuscript needs, where it is in the repository, and which part of the article it supports. Elsevier journals ask for research data to be deposited (for example Mendeley Data, Zenodo or GitHub with a Zenodo DOI) and cited in a Data Availability statement. The repository is organised so that it can be deposited as it stands.

## 1. Raw (synthetic) data

| Item | File(s) | Content | Supports |
|---|---|---|---|
| Plant configuration | `data/raw/plant_configuration.csv` | 8 plants: climate, load, shifts, age, dust, sensor offsets and noise | Table 2, Fig. 3 |
| Machine configuration | `data/raw/machine_configuration_seed{0,1,2}.csv` | 128 machines per replicate: age, load factor, wear-rate multipliers, sensor offsets | Section 4.2 |
| Machine-day stream | `data/raw/fleet_seed{0,1,2}_machine_days.csv.gz` | 93,440 rows per replicate: context, 8 sensor channels, production, energy, hidden health indices, fault label | Figs. 4–6, all models |
| Event log | `data/raw/fleet_seed{0,1,2}_events.csv` | failures and shocks with day, machine, component | Table 9, Fig. 15 |
| Plant summary | `results/data/plant_summary_seed0.csv` | plant-level means of the seed-0 replicate | Fig. 3 |

## 2. Source code

| Item | File(s) |
|---|---|
| Simulator | `src/gcdt/sim.py` |
| GCDT state filter, models A–E, FedAvg, metrics | `src/gcdt/core.py` |
| Experiment pipeline | `scripts/01`–`06` |
| Table and supplementary builders | `scripts/07`, `08` |
| Excel builder (datasheet and cost model) | `scripts/09_build_excel.py` |
| Figure scripts | `scripts/figures/fig01.py` … `fig18.py`, `graphical_abstract.py` |
| One-command reproduction | `scripts/run_all.py` |

## 3. Processed results (CSV)

| Analysis | File(s) | Article item |
|---|---|---|
| Diagnosis, 24 LOPO folds × 7 models | `results/diagnosis_lopo_results.csv`, `diagnosis_summary.csv` | Table 7, Fig. 7 |
| Statistical tests | `results/statistical_tests.csv` | Table 8 |
| Fold predictions (confusion matrices) | `results/data/diagnosis_predictions.pkl` | Fig. 8 |
| Learning curve | `results/learning_curve.csv` | Fig. 9 |
| Permutation importance | `results/permutation_importance.csv` | Fig. 9 |
| RUL prognosis | `results/rul_results.csv`, `results/data/rul_predictions_test.csv` | Table 9, Fig. 10 |
| Anomaly detection | `results/anomaly_results.csv`, `results/data/roc_pr_curves.pkl` | Fig. 11 |
| Energy benchmarking (EPI) | `results/benchmarking_epi.csv` | Fig. 12 |
| Set-point recommendations | `results/gcdt_recommended_setpoints.csv`, `results/data/local_twin_setpoints.csv`, `results/data/pareto_example_P1-M03.pkl` | Fig. 13 |
| Set-point validation | `results/optimisation_summary.csv`, `optimisation_validation_by_plant.csv` | Table 10, Fig. 14 |
| Maintenance policies | `results/maintenance_policy_results.csv`, `failures_by_plant_policy.csv`, `results/data/cumulative_maintenance_cost_kUSD.csv` | Table 11, Fig. 15 |
| Automatic maintenance log | `results/gcdt_maintenance_log.csv`, `results/data/gcdt_policy_events.csv` | Table 12, Fig. 16 |
| Delivery latency (push/pull) | `results/delivery_latency.csv` | Fig. 16 |
| Knowledge transfer | `results/knowledge_transfer_episodes.csv`, `results/data/transfer_matrix_shared.csv` | Fig. 17 |
| Sensitivity | `results/sensitivity_shift_window.csv`, `sensitivity_noise.csv` | Fig. 18 |

## 4. Figures and tables

- `results/figures/`: Figures 1–18 and the graphical abstract, as 600 dpi JPEG.
- `results/tables/`: Tables 1–12 as CSV, with Markdown versions of Tables 7–12.

## 5. Supplementary material

The supplementary items are in `supplementary/` and in `supplementary/Supplementary_Material.docx`.

| Item | Content |
|---|---|
| Table S1 | Macro-F1 by held-out plant and model |
| Table S2 | Class-wise F1 by model |
| Table S3 | Diagnosis results for all 24 folds × 7 models |
| Table S4 | Failures by plant and maintenance policy |
| Table S5 | Habitual vs GCDT set-points by plant |
| Table S6 | Knowledge-transfer matrix (source plant → receiving plant) |
| Table S7 | Sensitivity to site shift and baseline window |
| Table S8 | Complete GCDT work-order log |
| Figure S1 | Macro-F1 heatmap by held-out plant and model |
| Figure S2 | Class-wise F1 by model |

The data dictionary and machine configuration are in the Excel datasheet (sheets Data_Dictionary and Machine_Configuration_Seed0).

## 6. Excel data pack

- `datasheets/GCDT_Complete_Datasheet.xlsx`: every dataset and result above in one workbook, with a README index sheet and a data dictionary.
- `datasheets/GCDT_Cost_Evaluation.xlsx`: a formula-driven cost model.
  - Assumptions.
  - Simulation outputs.
  - Cost per policy.
  - Downtime-rate sensitivity.
  - Set-point energy and CO₂ economics.
  - Indicative ROI.

## 7. Submission files

`manuscript/` holds:

- the manuscript;
- the cover letter;
- the highlights;
- the integrity audit report;
- the graphical abstract.

## 8. Suggested Data Availability statement

> The synthetic datasets, Python source code, result tables, figure scripts and Excel workbooks that support the findings of this study are openly available in the GCDT repository at [GitHub URL / Zenodo DOI to be inserted on deposit]. All data were generated by the simulator included in the repository with fixed random seeds; no proprietary or personal data were used.

## 9. Points to note

- **All data are simulated.** No measured plant data are included.
- **Monetary values are illustrative assumptions.** These are listed in Table 3 and on the Assumptions sheet of the cost workbook.
- **E_federated was found after the main design.** The paper reports this ablation as a post-hoc finding.
- **Synthetic locations.** Location 1–8 are anonymised; their latitude and longitude are only simulator inputs for climate.
