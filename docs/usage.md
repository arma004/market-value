# Usage

## Download the external sources

```sh
export MARKET_VALUE_CONTACT="you@example.org"   # an email or URL; Wikimedia requires a contact
.venv/bin/python -m market_value.sources
```

Writes transfers (eordo/transfermarkt-data), the Deloitte Money League and award lists (Wikipedia) and monthly Wikipedia page views to `data/external/`. Files that already exist are skipped; `--refresh` downloads everything again. Each source can also be fetched alone, e.g. `python -m market_value.sources.awards`. The page views take at least four hours, and the first full run took about 41 hours with interruptions: Wikimedia allows 200 requests per minute to a client that names a contact (10 without), and there are about 43,000 article and redirect titles. The download saves its progress every 1,000 titles under `data/external/wikipedia/parts/`, so it can be stopped and restarted.

## Build the modelling dataset

```sh
.venv/bin/python -m market_value.data
```

This reads `data/raw/transfermarkt_datasets.duckdb` (read-only) and writes `data/processed/valuations.parquet`: one row per valuation of a top-5 league player, with features from the two years before the valuation date (most of them from the last 365 days). Rerun it whenever the raw snapshot is replaced. Other paths can be given with `--db` and `--out`; `--snapshot-only` skips the external sources.

## Split the data

```python
import pandas as pd

from market_value.config import DATASET_PATH
from market_value.split import fold_summary, season_folds, split_test

df = pd.read_parquet(DATASET_PATH)
dev, test = split_test(df)        # test = season 2025/26, keep it untouched until the final evaluation
folds = season_folds(dev)         # expanding window, validation seasons 2021/22 to 2024/25
print(fold_summary(dev, folds))
```

`folds` can be passed directly as `cv=folds` to scikit-learn's `cross_validate`, `GridSearchCV` or `RandomizedSearchCV`. Fit every preprocessing step inside the pipeline that is cross-validated, never on `dev` as a whole.

## Fit a model

```python
import pandas as pd
from sklearn.model_selection import cross_validate

from market_value.config import DATASET_PATH
from market_value.preprocessing import TARGET, build_model, model_columns
from market_value.split import season_folds, split_test

dev, test = split_test(pd.read_parquet(DATASET_PATH))
X, y = dev[model_columns()], dev[TARGET]
model = build_model("boosting")    # or "ridge"; adjust_drift=True divides by the Money League index
scores = cross_validate(model, X, y, cv=season_folds(dev), scoring="neg_mean_absolute_error")
print(-scores["test_score"])       # MAE on the log10 scale per validation season
```

`build_model` returns an unfitted pipeline from raw dataset columns to `log10(value)`. Every step that learns from data is inside it, so cross-validation fits it on the training seasons of each fold only.

## Tune the models

```sh
.venv/bin/python -m market_value.tuning
```

Runs the agreed searches in the season folds (40 random candidates for gradient boosting, a grid for Ridge) and then leaves out one feature group at a time from the best boosting model. Takes about four hours. Writes `reports/tuned_params.json`, the candidate tables `reports/tuning_*.csv` and the ablation `reports/ablation.csv`. `--n-iter` changes the number of boosting candidates.

## Compare models in the season folds

```sh
.venv/bin/python -m market_value.evaluate
```

Fits the overall median, the lookup baseline (median per league × position × age band), Ridge and gradient boosting on the training seasons of each fold and scores the validation season: MAE on the log10 scale, bias, median absolute percentage error overall and per value band, and MAE for known and new players. Once `reports/tuned_params.json` exists, the tuned models are scored as well. Writes `reports/cv_results.csv` and `reports/cv_results.md`. The test season is never scored here.

## Score the test season

```sh
.venv/bin/python -m market_value.final_test
```

Fits the frozen models (overall median, lookup baseline, tuned Ridge, tuned gradient boosting) on every development season and scores them on the test season 2025/26 with the same metrics, next to their validation means and with the bias per quarter. Writes `reports/test_results.csv`, `reports/test_results.md` and the fitted boosting pipeline `models/gradient_boosting.joblib`. The test season is meant to be scored once: a second run stops unless `--rerun` is passed.

Predict with the saved model:

```python
import joblib
import pandas as pd

from market_value.config import DATASET_PATH
from market_value.preprocessing import model_columns

rows = pd.read_parquet(DATASET_PATH).tail(5)
model = joblib.load("models/gradient_boosting.joblib")
print(10 ** model.predict(rows[model_columns()]))   # market values in euros
```

## Forecast the next update

```sh
.venv/bin/python -m market_value.forecast_tuning   # optional, about 45 minutes
.venv/bin/python -m market_value.forecast
```

`forecast` turns every valuation into a forecast pair (current value, next valuation within 365 days) and scores both baselines ("unchanged" and the median change per age band × value band), Ridge, gradient boosting with and without the market value model's gap, and the two-part model in folds grouped by the season of the next valuation. The first run fits the market value model once per season to get the gap and caches it in `data/processed/model_gap.parquet`; `--refresh-gap` recomputes it. Writes `reports/forecast_cv_results.*`, `reports/forecast_two_part.*` (chances and sizes, calibration) and `reports/forecast_gap_by_age.md`. Once `reports/forecast_params.json` exists, the tuned models are scored as well. `forecast_tuning --only classifier` reruns one search.

Chances and sizes for single pairs:

```python
from market_value.forecast import forecast_columns, load_pairs, split_forecast_test, training_rows, tuned_forecasts

dev, _ = split_forecast_test(load_pairs())
model = tuned_forecasts()["two-part boosting (tuned)"]
train = training_rows(dev)
model.fit(dev.loc[train, forecast_columns()], dev.loc[train, "log_change"])
latest = dev.tail(3)[forecast_columns()]
print(model.predict_proba(latest))       # chance of a downgrade, no change, an upgrade
print(10 ** model.predict_size(latest))  # value factor if downgraded, if upgraded
```

## Score the forecast on the test pairs

```sh
.venv/bin/python -m market_value.forecast_final_test
```

Fits both baselines, the tuned single regressor and the tuned two-part model on every development pair (pairs with a next valuation in 2019/20 left out) and scores them once on the pairs whose next valuation falls in 2025/26. Reports the forecast errors next to the validation means of `market_value.forecast`, the bias per quarter of the next valuation, the log loss and size errors of the two-part model against its baselines, and the calibration of the downgrade chance. Writes `reports/forecast_test_results.csv` and `.md`. Like the market value test, a second run stops unless `--rerun` is passed.

## Interpret the models

```sh
.venv/bin/python -m market_value.interpret
```

Fits the tuned market value model on the seasons before 2024/25 and the forecast's direction classifier on the pairs with a next valuation before 2024/25, then shuffles one feature group at a time on that season to see how much the loss rises, and reports partial dependence for age, minutes, club Elo, page views and past fees (market value) and for the model gap, age, last change and days since the update (forecast). The test-season errors per league, position, value band, age band and known or new player use the market value model fitted on every development season. Writes `reports/interpretation.md` and `reports/interpretation_importance.csv`; `--sample` sets the rows per partial dependence curve (default 3,000). Takes a few minutes.

## Predict transfer fees

```sh
.venv/bin/python -m market_value.fees
```

Builds one row per permanent paid transfer of a player with a top-5 valuation in the year before the window opens (eordo transfers, features from the last valuation before 1 June or 1 January), and scores both baselines ("fee = last value", "value × median ratio"), Ridge and a small boosting grid in the four transfer-season folds. Needs `data/processed/model_gap.parquet`, which `market_value.forecast` writes. Writes `reports/fee_cv_results.csv` and `.md`; takes about a minute.

```sh
.venv/bin/python -m market_value.fees --final-test
```

Fits the frozen fee models on every development season and scores them once on the transfers of 2025/26 (summer window 2025, where the source ends), with errors per buyer group and fee band. Writes `reports/fee_test_results.csv`, `.md` and `reports/fee_test_segments.csv`; a second run stops unless `--rerun` is passed.

## Rerun the notebooks

```sh
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/02_feature_analysis.ipynb
```
