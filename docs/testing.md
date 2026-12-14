# Testing

```sh
.venv/bin/python -m pytest
```

| File | What it checks |
|---|---|
| `tests/test_split.py` | Season assignment; the test set lies strictly after the development set; every fold trains only on earlier seasons, has no overlap, and the training part grows from fold to fold. Runs on synthetic data. |
| `tests/test_dataset.py` | On the built `data/processed/valuations.parquet`: no feature uses an event on or after the valuation date or older than the window, scrape-time columns are absent, one row per player and date, valid population and target. Skipped until the dataset has been built. |

Lint and format with ruff:

```sh
.venv/bin/ruff check src tests
.venv/bin/ruff format src tests
```
