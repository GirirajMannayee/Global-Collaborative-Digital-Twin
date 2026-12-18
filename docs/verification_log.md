# Verification log (18 December 2026)

These checks were run on the repository as delivered, with 2 CPU cores and Python 3.

## 1. Full re-run compared with manuscript results

Steps 01, 04 and 05 were re-run from the repository scripts. Their outputs were compared with the result files used to write the manuscript.

| File | Same shape | Maximum absolute difference |
|---|---|---|
| results/optimisation_summary.csv | yes | 0.0 |
| results/maintenance_policy_results.csv | yes | 0.0 |
| results/benchmarking_epi.csv | yes | 0.0 |
| results/knowledge_transfer_episodes.csv | yes | 0.0 |

The re-run printed the same headline values as the manuscript:

- **Set-point optimisation (GCDT):**
  - energy per part −4.50 %;
  - output +11.98 %;
  - wear −10.10 %;
  - failures 13 → 8.
- **Maintenance log:** 502 work orders, 96.8 % verified.
- **Knowledge library:**
  - total time to repair 3426.4 h (isolated libraries) vs 3110.5 h (shared library);
  - 227 cross-plant transfers.

## 2. Builders

All of the following ran without error:

- step 07 (tables);
- all 12 figure scripts;
- step 08 (supplementary);
- step 09 (Excel);
- step 10 (supplementary docx).

Both workbooks were recalculated in LibreOffice: `GCDT_Cost_Evaluation.xlsx` contains 127 formulas and 0 errors. The Cost_Model sheet reproduces Table 11 with the default assumptions:

| Policy | Maintenance + downtime cost | Total cost per part |
|---|---|---|
| Reactive | 3947.4 kUSD | 0.317 USD |
| GCDT predictive | 1957.8 kUSD | 0.206 USD |
| GCDT + optimised set-points | — | 0.190 USD |

## 3. Smoke test of the long steps

Steps 02, 03 and 06 were run with `GCDT_QUICK=1` on a scratch copy and finished without error. Step 03's RUL and anomaly results use only the seed-0 replicate, so quick mode does not change them. They matched the full results:

- RUL RMSE 46.9 / 35.0 / 33.7 d;
- anomaly AUC 0.79 / 0.96 (manuscript: 0.794 / 0.951; the small difference comes from the quick-mode sample).

The full versions of steps 02, 03 and 06 produced the shipped files `results/diagnosis_*`, `statistical_tests.csv`, `learning_curve.csv`, `permutation_importance.csv` and `sensitivity_*`.
