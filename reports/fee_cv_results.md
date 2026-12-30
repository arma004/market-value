# Transfer fees: season-fold results

Transfers per validation season: 2021/22: 295, 2022/23: 408, 2023/24: 480, 2024/25: 420. `mae` and `bias` of log10(fee), `mdape` of the fee, `within_25`: share of fees predicted within 25%. `(relative)` models learn log10(fee / last value).

| model | mae | bias | mdape | within_25 |
|---|---|---|---|---|
| fee = last value | 0.279 | 0.089 | 0.454 | 0.310 |
| value x median ratio | 0.279 | 0.081 | 0.448 | 0.302 |
| ridge alpha 10 | 0.246 | -0.020 | 0.400 | 0.321 |
| ridge alpha 10 (relative) | 0.246 | -0.019 | 0.400 | 0.320 |
| ridge alpha 100 | 0.243 | -0.014 | 0.390 | 0.320 |
| ridge alpha 100 (relative) | 0.243 | -0.011 | 0.389 | 0.319 |
| ridge alpha 1000 | 0.258 | -0.009 | 0.420 | 0.308 |
| ridge alpha 1000 (relative) | 0.242 | 0.005 | 0.378 | 0.331 |
| boosting 150 trees, 7 leaves, min leaf 20 | 0.242 | 0.030 | 0.381 | 0.343 |
| boosting 150 trees, 7 leaves, min leaf 20 (relative) | 0.243 | 0.031 | 0.397 | 0.331 |
| boosting 150 trees, 7 leaves, min leaf 50 | 0.241 | 0.031 | 0.375 | 0.339 |
| boosting 150 trees, 7 leaves, min leaf 50 (relative) | 0.244 | 0.029 | 0.403 | 0.327 |
| boosting 150 trees, 15 leaves, min leaf 20 | 0.242 | 0.023 | 0.378 | 0.347 |
| boosting 150 trees, 15 leaves, min leaf 20 (relative) | 0.246 | 0.025 | 0.397 | 0.322 |
| boosting 150 trees, 15 leaves, min leaf 50 | 0.243 | 0.022 | 0.381 | 0.337 |
| boosting 150 trees, 15 leaves, min leaf 50 (relative) | 0.246 | 0.020 | 0.397 | 0.331 |
| boosting 400 trees, 7 leaves, min leaf 20 | 0.242 | 0.023 | 0.390 | 0.335 |
| boosting 400 trees, 7 leaves, min leaf 20 (relative) | 0.246 | 0.025 | 0.402 | 0.321 |
| boosting 400 trees, 7 leaves, min leaf 50 | 0.245 | 0.021 | 0.396 | 0.336 |
| boosting 400 trees, 7 leaves, min leaf 50 (relative) | 0.247 | 0.019 | 0.400 | 0.324 |
| boosting 400 trees, 15 leaves, min leaf 20 | 0.246 | 0.016 | 0.392 | 0.331 |
| boosting 400 trees, 15 leaves, min leaf 20 (relative) | 0.251 | 0.017 | 0.400 | 0.313 |
| boosting 400 trees, 15 leaves, min leaf 50 | 0.248 | 0.011 | 0.400 | 0.326 |
| boosting 400 trees, 15 leaves, min leaf 50 (relative) | 0.249 | 0.011 | 0.400 | 0.327 |

## MAE per validation season

| model | mae 2021/22 | mae 2022/23 | mae 2023/24 | mae 2024/25 |
|---|---|---|---|---|
| fee = last value | 0.281 | 0.299 | 0.272 | 0.264 |
| value x median ratio | 0.281 | 0.299 | 0.271 | 0.264 |
| ridge alpha 10 | 0.252 | 0.253 | 0.251 | 0.229 |
| ridge alpha 10 (relative) | 0.252 | 0.253 | 0.251 | 0.229 |
| ridge alpha 100 | 0.249 | 0.246 | 0.249 | 0.226 |
| ridge alpha 100 (relative) | 0.252 | 0.247 | 0.247 | 0.224 |
| ridge alpha 1000 | 0.268 | 0.254 | 0.266 | 0.244 |
| ridge alpha 1000 (relative) | 0.252 | 0.247 | 0.245 | 0.224 |
| boosting 150 trees, 7 leaves, min leaf 20 | 0.257 | 0.252 | 0.238 | 0.220 |
| boosting 150 trees, 7 leaves, min leaf 20 (relative) | 0.265 | 0.249 | 0.240 | 0.219 |
| boosting 150 trees, 7 leaves, min leaf 50 | 0.257 | 0.250 | 0.237 | 0.222 |
| boosting 150 trees, 7 leaves, min leaf 50 (relative) | 0.266 | 0.250 | 0.241 | 0.220 |
| boosting 150 trees, 15 leaves, min leaf 20 | 0.257 | 0.251 | 0.243 | 0.219 |
| boosting 150 trees, 15 leaves, min leaf 20 (relative) | 0.270 | 0.252 | 0.241 | 0.220 |
| boosting 150 trees, 15 leaves, min leaf 50 | 0.255 | 0.251 | 0.244 | 0.222 |
| boosting 150 trees, 15 leaves, min leaf 50 (relative) | 0.269 | 0.250 | 0.245 | 0.221 |
| boosting 400 trees, 7 leaves, min leaf 20 | 0.259 | 0.257 | 0.234 | 0.218 |
| boosting 400 trees, 7 leaves, min leaf 20 (relative) | 0.269 | 0.254 | 0.241 | 0.220 |
| boosting 400 trees, 7 leaves, min leaf 50 | 0.266 | 0.250 | 0.242 | 0.222 |
| boosting 400 trees, 7 leaves, min leaf 50 (relative) | 0.270 | 0.251 | 0.245 | 0.222 |
| boosting 400 trees, 15 leaves, min leaf 20 | 0.257 | 0.258 | 0.247 | 0.223 |
| boosting 400 trees, 15 leaves, min leaf 20 (relative) | 0.273 | 0.257 | 0.247 | 0.227 |
| boosting 400 trees, 15 leaves, min leaf 50 | 0.261 | 0.256 | 0.249 | 0.226 |
| boosting 400 trees, 15 leaves, min leaf 50 (relative) | 0.268 | 0.254 | 0.247 | 0.227 |
