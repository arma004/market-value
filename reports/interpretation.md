# Interpretation

## Market value model

### What it relies on

Tuned gradient boosting fitted on the seasons before 2024/25 and scored on that season. `rise`: increase of the log10 MAE when the group is shuffled (mean of five shuffles).

| group | rise | sd |
|---|---|---|
| playing time | 0.268 | 0.004 |
| profile | 0.151 | 0.002 |
| popularity | 0.087 | 0.002 |
| transfers | 0.069 | 0.001 |
| club and league | 0.057 | 0.001 |
| output | 0.033 | 0.000 |
| absences | 0.007 | 0.000 |
| position | 0.006 | 0.000 |
| awards | 0.003 | 0.000 |

### Partial dependence: `age`

Prediction in € million (geometric mean).

| quantile | value | value €m |
|---|---|---|
| 5% | 19.105 | 7.548 |
| 25% | 22.302 | 6.110 |
| 50% | 25.440 | 5.126 |
| 75% | 28.825 | 4.077 |
| 95% | 33.552 | 1.448 |

### Partial dependence: `minutes`

Prediction in € million (geometric mean).

| quantile | value | value €m |
|---|---|---|
| 5% | 0.000 | 2.970 |
| 25% | 339.000 | 3.374 |
| 50% | 1285.500 | 5.138 |
| 75% | 2291.500 | 5.985 |
| 95% | 3383.050 | 6.686 |

### Partial dependence: `club_elo`

Prediction in € million (geometric mean).

| quantile | value | value €m |
|---|---|---|
| 5% | 1298.994 | 3.299 |
| 25% | 1434.665 | 3.810 |
| 50% | 1532.349 | 4.362 |
| 75% | 1633.481 | 4.868 |
| 95% | 1818.303 | 5.212 |

### Partial dependence: `page_views_12m`

Prediction in € million (geometric mean).

| quantile | value | value €m |
|---|---|---|
| 5% | 805.650 | 3.745 |
| 25% | 12789.000 | 3.758 |
| 50% | 46870.500 | 4.243 |
| 75% | 189324.500 | 5.007 |
| 95% | 862738.600 | 5.758 |

### Partial dependence: `max_paid_fee`

Prediction in € million (geometric mean).

| quantile | value | value €m |
|---|---|---|
| 5% | 753900.000 | 4.131 |
| 25% | 3500000.000 | 4.286 |
| 50% | 10000000.000 | 4.568 |
| 75% | 22000000.000 | 4.875 |
| 95% | 53000000.000 | 4.800 |

### Where it fails

Test season 2025/26, model fitted on every development season (as in the final test). Reporting only: nothing was changed on these results.

#### Per league

| segment | rows | mae | bias | mdape |
|---|---|---|---|---|
| Bundesliga | 1364 | 0.150 | -0.078 | 0.256 |
| LaLiga | 1498 | 0.168 | -0.011 | 0.270 |
| Ligue 1 | 1398 | 0.172 | -0.048 | 0.291 |
| Premier League | 1603 | 0.124 | -0.025 | 0.191 |
| Serie A | 1483 | 0.163 | -0.084 | 0.276 |

#### Per position

| segment | rows | mae | bias | mdape |
|---|---|---|---|---|
| Attack | 2054 | 0.155 | -0.052 | 0.252 |
| Defender | 2334 | 0.153 | -0.050 | 0.247 |
| Goalkeeper | 715 | 0.176 | -0.015 | 0.282 |
| Midfield | 2243 | 0.150 | -0.054 | 0.247 |

#### Per value band (Transfermarkt)

| segment | rows | mae | bias | mdape |
|---|---|---|---|---|
| under €1m | 980 | 0.226 | 0.090 | 0.424 |
| €1-5m | 2239 | 0.165 | -0.051 | 0.281 |
| €5-20m | 2479 | 0.152 | -0.090 | 0.255 |
| €20m+ | 1648 | 0.104 | -0.064 | 0.178 |

#### Per age band

| segment | rows | mae | bias | mdape |
|---|---|---|---|---|
| <=20 | 1148 | 0.247 | -0.131 | 0.396 |
| 21-23 | 1656 | 0.160 | -0.071 | 0.250 |
| 24-26 | 1744 | 0.127 | -0.051 | 0.212 |
| 27-29 | 1409 | 0.122 | -0.019 | 0.221 |
| 30-32 | 815 | 0.132 | 0.029 | 0.250 |
| 33+ | 574 | 0.155 | 0.009 | 0.276 |

#### Per known player

| segment | rows | mae | bias | mdape |
|---|---|---|---|---|
| known | 6145 | 0.137 | -0.034 | 0.234 |
| new | 1201 | 0.245 | -0.124 | 0.377 |

## Next-update forecast

### What the direction classifier relies on

Fitted on the pairs with a next valuation before 2024/25 (2019/20 left out) and scored on that season. `rise`: increase of the log loss when the group is shuffled.

| group | rise | sd |
|---|---|---|
| current value and last update | 0.161 | 0.004 |
| profile | 0.108 | 0.003 |
| absences | 0.013 | 0.001 |
| club and league | 0.010 | 0.001 |
| playing time | 0.010 | 0.001 |
| model gap | 0.009 | 0.001 |
| transfers | 0.005 | 0.001 |
| position | 0.002 | 0.000 |
| output | 0.001 | 0.000 |
| popularity | 0.001 | 0.000 |
| awards | -0.001 | 0.000 |

### Partial dependence: `model_gap`

Mean chance of a downgrade.

| quantile | value | chance of downgrade |
|---|---|---|
| 5% | -0.318 | 0.444 |
| 25% | -0.123 | 0.413 |
| 50% | -0.017 | 0.396 |
| 75% | 0.090 | 0.359 |
| 95% | 0.313 | 0.316 |

### Partial dependence: `age`

Mean chance of a downgrade.

| quantile | value | chance of downgrade |
|---|---|---|
| 5% | 19.091 | 0.276 |
| 25% | 22.150 | 0.309 |
| 50% | 25.321 | 0.357 |
| 75% | 28.674 | 0.425 |
| 95% | 33.378 | 0.580 |

### Partial dependence: `last_change`

Mean chance of a downgrade.

| quantile | value | chance of downgrade |
|---|---|---|
| 5% | -0.176 | 0.503 |
| 25% | -0.073 | 0.521 |
| 50% | 0.000 | 0.403 |
| 75% | 0.051 | 0.244 |
| 95% | 0.301 | 0.149 |

### Partial dependence: `days_since_update`

Mean chance of a downgrade.

| quantile | value | chance of downgrade |
|---|---|---|
| 5% | 64.000 | 0.379 |
| 25% | 92.000 | 0.375 |
| 50% | 160.000 | 0.399 |
| 75% | 190.000 | 0.400 |
| 95% | 205.000 | 0.397 |
