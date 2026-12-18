# Reproducibility notes

## Environment

The code was tested with:

- Python 3.11
- numpy 2.x and pandas 3.x
- scikit-learn 1.7–1.8 and scipy 1.16
- matplotlib 3.10 and openpyxl 3.1

Gradient-boosting results can differ in the last digits across scikit-learn versions. Macro-F1 values agree to about ±0.005.

## Seeds

- **Replicates:** use seeds 0, 1 and 2. The seed sets machine draws, weather, load, degradation and sensor noise.
- **Models:** use `random_state=0`.
- **Policy and set-point re-simulations:** use common random numbers, so every policy sees the same weather, load and shock sequence.

## Threads

Set `OMP_NUM_THREADS` *before* Python starts (the scripts default to 1). If several processes compete for cores, scikit-learn's histogram gradient boosting slows by a factor of 10–30.

## Run times (2 CPU cores)

| Step | Time |
|---|---|
| 01 data generation (3 replicates) | ≈ 20 s |
| 02 leave-one-plant-out diagnosis (7 models × 24 folds) | ≈ 35 min |
| 03 prognosis, anomaly, importance, learning curve | ≈ 20 min |
| 04 benchmarking and optimisation | ≈ 3 min |
| 05 maintenance policies, log, knowledge library | ≈ 1 min |
| 06 sensitivity | ≈ 30 min |
| 07–09 tables, supplementary, Excel | ≈ 2 min |
| figures | ≈ 3 min |

## Checks

- `scripts/04` and `scripts/05` were re-run from this repository. Their outputs were compared with the result files used in the manuscript; see `docs/verification_log.md`.
- `GCDT_Cost_Evaluation.xlsx` reproduces Table 11's cost-per-part values from the simulation outputs and the Table 3 assumptions.
