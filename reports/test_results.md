# Test season results

Models fitted on every development season and scored once on 7,346 valuations from 2025-08-11 to 2026-06-11. `mae` and `bias` on the log10 scale, `mdape` as a share of the value; `known` players have rows in the development set.

| model | mae | bias | mdape | mae_known | mae_new | mdape_<1m | mdape_1-5m | mdape_5-20m | mdape_20m+ |
|---|---|---|---|---|---|---|---|---|---|
| overall median | 0.585 | -0.237 | 0.800 | 0.589 | 0.564 | 6.500 | 0.400 | 0.700 | 0.900 |
| lookup baseline | 0.487 | -0.226 | 0.700 | 0.476 | 0.545 | 2.819 | 0.500 | 0.625 | 0.818 |
| ridge (tuned) | 0.231 | -0.058 | 0.389 | 0.217 | 0.297 | 0.681 | 0.359 | 0.385 | 0.340 |
| gradient boosting (tuned) | 0.155 | -0.048 | 0.253 | 0.137 | 0.245 | 0.424 | 0.283 | 0.249 | 0.178 |

## Test against validation

Validation: mean over the four season folds.

| model | validation mae | test mae | validation mdape | test mdape |
|---|---|---|---|---|
| overall median | 0.585 | 0.585 | 0.820 | 0.800 |
| lookup baseline | 0.484 | 0.487 | 0.717 | 0.700 |
| ridge (tuned) | 0.220 | 0.231 | 0.380 | 0.389 |
| gradient boosting (tuned) | 0.151 | 0.155 | 0.255 | 0.253 |

## Bias per quarter of the test season

| model | 2025Q3 | 2025Q4 | 2026Q1 | 2026Q2 |
|---|---|---|---|---|
| overall median | 0.581 | -0.175 | -0.454 | -0.261 |
| lookup baseline | 0.184 | -0.172 | -0.390 | -0.251 |
| ridge (tuned) | -0.086 | -0.022 | -0.149 | -0.077 |
| gradient boosting (tuned) | -0.233 | -0.028 | -0.102 | -0.056 |
