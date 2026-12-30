# Testing

```sh
.venv/bin/python -m pytest
```

| File | What it checks |
|---|---|
| `tests/test_split.py` | Season assignment; the test set lies strictly after the development set; every fold trains only on earlier seasons, has no overlap, and the training part grows from fold to fold. Runs on synthetic data. |
| `tests/test_elo.py` | Club Elo ratings on synthetic schedules: zero-sum updates, pre-game ratings unaffected by later games, newcomer ratings, burn-in seeds that only use games before the burn-in end. |
| `tests/test_tuning.py` | Tuning helpers on synthetic rows: dropping a feature group removes its columns, unknown columns are refused, the search table reports train and validation MAE with the best first, the ablation has one row per group, tuned parameters and dropped groups reach the evaluation. |
| `tests/test_final_test.py` | Test-season scoring on synthetic rows: the frozen models are fitted on the development rows only, known and new players are scored separately, the bias is reported per quarter, and a second run is refused without `--rerun`. |
| `tests/test_forecast.py` | Next-update forecast on synthetic rows: previous and next valuations strictly before and after the origin, pairs drop next valuations beyond 365 days, target folds train only on earlier targets and never on the pandemic season, the gap only uses earlier seasons, the lookups fall back to coarser cells, the two-part model's chances sum to one and its sizes keep their sign, scores and searches name their metric. |
| `tests/test_forecast_final_test.py` | Forecast test scoring on synthetic pairs: every frozen model is scored on the test pairs, the pandemic season stays out of training, the bias is reported per quarter of the next valuation, and a second run is refused without `--rerun`. |
| `tests/test_interpret.py` | Interpretation helpers on synthetic data: shuffling a used group raises the loss and noise does not, a group's columns move together and the input stays untouched, partial dependence follows a linear effect, segment errors and value bands keep their order. |
| `tests/test_fees.py` | Transfer fees on synthetic tables: the cut-off is the window opening, a move listed by both clubs counts once with the buyer's league, the buyer's league comes from the club name when only the seller lists the move, loans, unpaid and ambiguous moves are dropped, features come from the last valuation before the cut-off and within a year, folds train only on earlier seasons, the ratio baseline, and the frozen models on a test season. |
| `tests/test_baseline.py` | Lookup baseline and metrics on hand-computed examples: age bands, cell medians from the training rows, fallback to coarser groups, percentage error, known and new players, value bands. |
| `tests/test_preprocessing.py` | Preprocessing on synthetic rows: structural gaps get their meaning, calendar gaps stay NaN for boosting, imputers learn from training rows only, rare and unseen citizenships are pooled, the drift adjustment adds the index back and refuses a missing index; both pipelines run on the last season fold; every dataset column is either an input or listed as not a feature. |
| `tests/test_external.py` | As-of logic of the external features on synthetic tables: page views only from complete months before the valuation and NaN before July 2015, awards only from editions announced before the valuation and NaN before an award existed, transfers only after their window closed, the latest Money League published before the valuation. |
| `tests/test_dataset.py` | On the built `data/processed/valuations.parquet`: no feature uses an event on or after the valuation date or older than the two-year lookback, scrape-time and transfer columns are absent, one row per player and date, valid population and target, consistent minutes, absences and Elo ranges, EU status after Brexit. Skipped until the dataset has been built. |

Lint and format with ruff:

```sh
.venv/bin/ruff check src tests
.venv/bin/ruff format src tests
```
