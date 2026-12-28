# Next-update forecast: season-fold results

Pairs grouped by the season of the next valuation, validated on 2021/22 to 2024/25. `mae` and `bias` of the log10 change, `mdape` of the next value, directions with changes under 0.02 (about 5 %) counted as unchanged.

| model | mae | bias | mdape | direction_accuracy | recall_down | recall_up |
|---|---|---|---|---|---|---|
| unchanged | 0.092 | 0.001 | 0.167 | 0.329 | 0.000 | 0.000 |
| lookup age x value | 0.088 | -0.010 | 0.151 | 0.397 | 0.258 | 0.013 |
| ridge | 0.089 | -0.001 | 0.148 | 0.512 | 0.686 | 0.600 |
| gradient boosting without gap | 0.087 | 0.003 | 0.143 | 0.520 | 0.686 | 0.640 |
| gradient boosting | 0.087 | 0.003 | 0.143 | 0.521 | 0.684 | 0.643 |
| two-part boosting | 0.087 | 0.002 | 0.142 | 0.525 | 0.688 | 0.652 |
| gradient boosting (tuned) | 0.084 | -0.011 | 0.131 | 0.516 | 0.588 | 0.350 |
| two-part boosting (tuned) | 0.086 | 0.002 | 0.140 | 0.524 | 0.674 | 0.637 |

## MAE per validation season

| model | mae 2021/22 | mae 2022/23 | mae 2023/24 | mae 2024/25 |
|---|---|---|---|---|
| unchanged | 0.089 | 0.095 | 0.091 | 0.093 |
| lookup age x value | 0.085 | 0.092 | 0.088 | 0.089 |
| ridge | 0.089 | 0.092 | 0.088 | 0.088 |
| gradient boosting without gap | 0.087 | 0.090 | 0.085 | 0.086 |
| gradient boosting | 0.087 | 0.090 | 0.085 | 0.086 |
| two-part boosting | 0.086 | 0.089 | 0.085 | 0.086 |
| gradient boosting (tuned) | 0.082 | 0.087 | 0.084 | 0.084 |
| two-part boosting (tuned) | 0.086 | 0.089 | 0.084 | 0.085 |
