| Model | Accuracy (mean ± SD) | Macro-F1 (mean ± SD) | Fault recall (%) | False-alarm rate (%) | Wrong-class fault days per fold |
|---|---|---|---|---|---|
| A: Independent twins | 0.591 ± 0.200 | 0.183 ± 0.053 | 2.8 | 0.1 | 58 |
| B: Fleet thresholds | 0.797 ± 0.108 | 0.627 ± 0.091 | 73.9 | 7.6 | 926 |
| C: Centralised pooled | 0.859 ± 0.064 | 0.705 ± 0.090 | 85.5 | 8.2 | 590 |
| D: Federated (FedAvg) | 0.870 ± 0.063 | 0.727 ± 0.111 | 84.0 | 8.6 | 447 |
| E: GCDT (proposed) | 0.876 ± 0.046 | 0.736 ± 0.102 | 87.6 | 6.3 | 474 |
| E without temporal filter (ablation) | 0.799 ± 0.062 | 0.620 ± 0.095 | 78.2 | 9.9 | 712 |
| E trained by FedAvg (ablation) | 0.878 ± 0.045 | 0.754 ± 0.094 | 82.5 | 4.3 | 382 |