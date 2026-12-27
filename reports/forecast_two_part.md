# Two-part forecast: direction and size

Season folds as above. `log_loss` of the chance of a downgrade, no change or an upgrade; `mae_size_*`: log10 error of the predicted size within the actual downgrades and upgrades.

| model | log_loss | mae_size_down | mae_size_up |
|---|---|---|---|
| overall shares | 1.089 | nan | nan |
| lookup age x value | 1.010 | 0.045 | 0.088 |
| two-part boosting | 0.917 | 0.043 | 0.083 |

## Calibration of the downgrade chance

| predicted chance | pairs | predicted | actual |
|---|---|---|---|
| (-0.001, 0.1] | 4930.000 | 0.063 | 0.072 |
| (0.1, 0.2] | 5152.000 | 0.145 | 0.181 |
| (0.2, 0.3] | 3200.000 | 0.248 | 0.309 |
| (0.3, 0.4] | 3203.000 | 0.350 | 0.425 |
| (0.4, 0.5] | 3504.000 | 0.452 | 0.521 |
| (0.5, 0.6] | 3775.000 | 0.550 | 0.589 |
| (0.6, 0.7] | 3656.000 | 0.648 | 0.673 |
| (0.7, 0.8] | 2445.000 | 0.746 | 0.759 |
| (0.8, 0.9] | 990.000 | 0.839 | 0.816 |
| (0.9, 1.0] | 62.000 | 0.913 | 0.903 |
