# Season-fold results

Mean over the validation seasons 2021/22 to 2024/25. `mae` and `bias` on the log10 scale, `mdape` as a share of the value.

| model | mae | bias | mdape | mae_known | mae_new | mdape_<1m | mdape_1-5m | mdape_5-20m | mdape_20m+ |
|---|---|---|---|---|---|---|---|---|---|
| overall median | 0.585 | -0.047 | 0.820 | 0.554 | 0.706 | 7.750 | 0.400 | 0.700 | 0.900 |
| lookup baseline | 0.484 | -0.105 | 0.717 | 0.466 | 0.556 | 2.938 | 0.500 | 0.635 | 0.841 |
| ridge | 0.221 | -0.009 | 0.382 | 0.209 | 0.269 | 0.608 | 0.345 | 0.355 | 0.357 |
| gradient boosting | 0.164 | -0.006 | 0.281 | 0.153 | 0.211 | 0.399 | 0.302 | 0.255 | 0.207 |

## MAE per validation season

| model | mae 2021/22 | mae 2022/23 | mae 2023/24 | mae 2024/25 |
|---|---|---|---|---|
| overall median | 0.573 | 0.595 | 0.584 | 0.587 |
| lookup baseline | 0.476 | 0.485 | 0.485 | 0.493 |
| ridge | 0.210 | 0.224 | 0.228 | 0.225 |
| gradient boosting | 0.161 | 0.165 | 0.167 | 0.165 |
