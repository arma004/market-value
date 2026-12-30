# Transfer fees: test season results

Models fitted on every development season and scored once on the 424 transfers of season 2025/26 (the source ends after the summer window). `mae` and `bias` of log10(fee), `mdape` of the fee, `within_25`: share of fees predicted within 25%.

| model | mae | bias | mdape | within_25 |
|---|---|---|---|---|
| fee = last value | 0.270 | 0.034 | 0.374 | 0.363 |
| value x median ratio | 0.270 | 0.016 | 0.376 | 0.333 |
| ridge alpha 1000 (relative) | 0.233 | -0.025 | 0.368 | 0.389 |
| boosting 150 trees, 7 leaves, min leaf 50 | 0.233 | -0.021 | 0.352 | 0.361 |

## Test against validation

Validation: mean over the four season folds.

| model | validation mae | test mae | validation mdape | test mdape |
|---|---|---|---|---|
| fee = last value | 0.279 | 0.270 | 0.454 | 0.374 |
| value x median ratio | 0.279 | 0.270 | 0.448 | 0.376 |
| ridge alpha 1000 (relative) | 0.242 | 0.233 | 0.378 | 0.368 |
| boosting 150 trees, 7 leaves, min leaf 50 | 0.241 | 0.233 | 0.375 | 0.352 |

## MAE per buyer

| segment | transfers | fee = last value | value x median ratio | ridge alpha 1000 (relative) | boosting 150 trees, 7 leaves, min leaf 50 | bias boosting 150 trees, 7 leaves, min leaf 50 |
|---|---|---|---|---|---|---|
| Premier League | 89 | 0.190 | 0.199 | 0.155 | 0.170 | -0.041 |
| other top-5 league | 203 | 0.303 | 0.302 | 0.256 | 0.249 | -0.001 |
| outside the top five | 132 | 0.273 | 0.268 | 0.249 | 0.250 | -0.039 |

## MAE per fee band

| segment | transfers | fee = last value | value x median ratio | ridge alpha 1000 (relative) | boosting 150 trees, 7 leaves, min leaf 50 | bias boosting 150 trees, 7 leaves, min leaf 50 |
|---|---|---|---|---|---|---|
| under €1m | 34 | 0.654 | 0.640 | 0.539 | 0.543 | 0.513 |
| €1-5m | 118 | 0.290 | 0.283 | 0.225 | 0.231 | 0.040 |
| €5-20m | 165 | 0.243 | 0.245 | 0.229 | 0.223 | -0.101 |
| €20m+ | 107 | 0.166 | 0.176 | 0.150 | 0.153 | -0.136 |
