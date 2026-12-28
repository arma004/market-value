# Next-update forecast: test results

Models fitted on every development pair (2019/20 left out) and scored once on 7,151 pairs whose next valuation falls between 2025-09-12 and 2026-06-11. `mae` and `bias` of the log10 change, `mdape` of the next value.

| model | mae | bias | mdape | direction_accuracy | recall_down | recall_up |
|---|---|---|---|---|---|---|
| unchanged | 0.097 | -0.011 | 0.167 | 0.284 | 0.000 | 0.000 |
| lookup age x value | 0.092 | -0.023 | 0.143 | 0.377 | 0.261 | 0.000 |
| gradient boosting (tuned) | 0.085 | -0.025 | 0.115 | 0.559 | 0.663 | 0.416 |
| two-part boosting (tuned) | 0.085 | -0.012 | 0.125 | 0.563 | 0.725 | 0.632 |

## Test against validation

Validation: mean over the four target folds.

| model | validation mae | test mae | validation mdape | test mdape | validation direction | test direction |
|---|---|---|---|---|---|---|
| unchanged | 0.092 | 0.097 | 0.167 | 0.167 | 0.329 | 0.284 |
| lookup age x value | 0.088 | 0.092 | 0.151 | 0.143 | 0.397 | 0.377 |
| gradient boosting (tuned) | 0.084 | 0.085 | 0.129 | 0.115 | 0.517 | 0.559 |
| two-part boosting (tuned) | 0.086 | 0.085 | 0.139 | 0.125 | 0.524 | 0.563 |

## Bias per quarter of the next valuation

| model | 2025Q3 | 2025Q4 | 2026Q1 | 2026Q2 |
|---|---|---|---|---|
| unchanged | -0.015 | -0.013 | -0.079 | 0.014 |
| lookup age x value | -0.033 | -0.023 | -0.085 | 0.001 |
| gradient boosting (tuned) | -0.044 | -0.025 | -0.084 | -0.003 |
| two-part boosting (tuned) | -0.026 | -0.010 | -0.072 | 0.006 |

## Direction and size

`log_loss` of the chance of a downgrade, no change or an upgrade; `mae_size_*`: log10 error of the predicted size within the actual downgrades and upgrades.

| model | log_loss | mae_size_down | mae_size_up | validation log_loss | validation mae_size_down | validation mae_size_up |
|---|---|---|---|---|---|---|
| overall shares | 1.089 | nan | nan | 1.089 | nan | nan |
| lookup age x value | 0.978 | 0.040 | 0.100 | 1.010 | 0.045 | 0.088 |
| two-part boosting | 0.857 | 0.036 | 0.093 | 0.917 | 0.043 | 0.083 |

## Calibration of the downgrade chance

| predicted chance | pairs | predicted | actual |
|---|---|---|---|
| (-0.001, 0.1] | 1077 | 0.066 | 0.060 |
| (0.1, 0.2] | 1158 | 0.143 | 0.162 |
| (0.2, 0.3] | 613 | 0.246 | 0.269 |
| (0.3, 0.4] | 612 | 0.354 | 0.391 |
| (0.4, 0.5] | 703 | 0.451 | 0.468 |
| (0.5, 0.6] | 898 | 0.550 | 0.579 |
| (0.6, 0.7] | 960 | 0.650 | 0.714 |
| (0.7, 0.8] | 738 | 0.745 | 0.809 |
| (0.8, 0.9] | 369 | 0.841 | 0.940 |
| (0.9, 1.0] | 23 | 0.918 | 1.000 |
