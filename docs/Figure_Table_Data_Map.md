# Figure, table and data map

| Item | Title (short) | Script | Data source |
|---|---|---|---|
| Fig. 1 | GCDT architecture | scripts/figures/fig01.py | schematic |
| Fig. 2 | Methodology flowchart | scripts/figures/fig02.py | schematic |
| Fig. 3 | Fleet context by plant | scripts/figures/fig03.py | results/data/plant_summary_seed0.csv |
| Fig. 4 | Operating heterogeneity | scripts/figures/fig04.py | data/raw/fleet_seed0_machine_days.csv.gz |
| Fig. 5 | Degradation trajectories | scripts/figures/fig05.py | data/raw/fleet_seed0_machine_days.csv.gz |
| Fig. 6 | Site shift: raw vs machine states | scripts/figures/fig06.py | data/raw/fleet_seed0_machine_days.csv.gz |
| Fig. 7 | LOPO diagnostic benchmark | scripts/figures/fig07_09.py | results/diagnosis_lopo_results.csv |
| Fig. 8 | Confusion matrices | scripts/figures/fig07_09.py | results/data/diagnosis_predictions.pkl |
| Fig. 9 | Learning curve, ablation, importance | scripts/figures/fig07_09.py | results/learning_curve.csv, permutation_importance.csv |
| Fig. 10 | RUL prognosis | scripts/figures/fig10_11.py | results/rul_results.csv, data/rul_predictions_test.csv |
| Fig. 11 | Anomaly detection ROC/PR | scripts/figures/fig10_11.py | results/anomaly_results.csv, data/roc_pr_curves.pkl |
| Fig. 12 | Energy benchmarking (EPI) | scripts/figures/fig12_14.py | results/benchmarking_epi.csv |
| Fig. 13 | Pareto set-point optimisation | scripts/figures/fig12_14.py | results/data/pareto_example_P1-M03.pkl, gcdt_recommended_setpoints.csv |
| Fig. 14 | Re-simulated set-point effect | scripts/figures/fig12_14.py | results/optimisation_validation_by_plant.csv |
| Fig. 15 | Maintenance policies | scripts/figures/fig15_17.py | results/maintenance_policy_results.csv, data/cumulative_maintenance_cost_kUSD.csv |
| Fig. 16 | Maintenance log and delivery | scripts/figures/fig15_17.py | results/gcdt_maintenance_log.csv, delivery_latency.csv |
| Fig. 17 | Knowledge transfer | scripts/figures/fig15_17.py | results/knowledge_transfer_episodes.csv, data/transfer_matrix_shared.csv |
| Fig. 18 | Sensitivity | scripts/figures/fig18.py | results/sensitivity_shift_window.csv, sensitivity_noise.csv |
| Graphical abstract | | scripts/figures/graphical_abstract.py | headline results |
| Table 1 | Literature comparison | (manuscript text) | results/tables/Table_1_literature_comparison.csv |
| Table 2 | Fleet configuration | 01_generate_data.py | data/raw/plant_configuration.csv, results/tables/Table_2_fleet_configuration.csv |
| Table 3 | Parameters | (manuscript text) | results/tables/Table_3_parameters.csv |
| Table 4 | Monitored variables | (manuscript text) | results/tables/Table_4_monitored_variables.csv |
| Table 5 | Fault classes and library | (manuscript text) | results/tables/Table_5_fault_classes_library.csv |
| Table 6 | Architectures compared | (manuscript text) | results/tables/Table_6_architectures.csv |
| Table 7 | Diagnostic performance | 07_build_tables.py | results/diagnosis_summary.csv |
| Table 8 | Statistical tests | 07_build_tables.py | results/statistical_tests.csv |
| Table 9 | RUL prognosis | 07_build_tables.py | results/rul_results.csv |
| Table 10 | Set-point effect | 07_build_tables.py | results/optimisation_summary.csv |
| Table 11 | Maintenance policies | 07_build_tables.py | results/maintenance_policy_results.csv |
| Table 12 | Work-order log sample | 07_build_tables.py | results/gcdt_maintenance_log.csv |
| Tables S1–S8, Figs. S1–S2 | Supplementary | 08_supplementary.py | results/* |
| Cost workbook | | 09_build_excel.py | results/maintenance_policy_results.csv, optimisation_validation_by_plant.csv |
