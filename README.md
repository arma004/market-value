# market-value

Estimates the market value and transfer fee of players in Europe's top-5 football leagues from their profile and on-pitch record.

| | |
|---|---|
| [📈 Project report](reports/report.md) | Question, approach, test results, drivers and limitations |
| [🧠 Technical decisions](docs/decisions.md) | Problem framing, data source and trade-offs |
| [🗂️ Data](data/README.md) | Source, licence, download and columns excluded from modelling |
| [📖 Usage guide](docs/usage.md) | Building the dataset, splitting it, rerunning the exploration |
| [🧪 Testing](docs/testing.md) | Split and leakage tests, linting |
| [📊 Data exploration](notebooks/01_data_exploration.ipynb) | Population, target, time structure, feature signals and modelling implications |
| [🔎 Feature analysis](notebooks/02_feature_analysis.ipynb) | Missing values by cause, skewness, redundancy, signal, categorical levels and market drift |

## Description

Market values for players in the Premier League, LaLiga, Serie A, Bundesliga and Ligue 1 are published as expert and crowd estimates. This project models them from information that is known about a player at a given date: age, position, physical profile, playing time and output in all competitions, absences, club and opponent strength (Elo), club revenue, transfer history, individual awards and Wikipedia popularity. Past valuations are deliberately left out, so the model explains value instead of tracking it, and large gaps between estimate and listed value point to players worth a closer look.

The work runs in stages:

1. **Market value:** one row per player and cut-off date, scored against a lookup baseline (median value per league × position × age band).
2. **Next update:** the chance that the next Transfermarkt update goes down, stays or goes up, and its size, from the current value, the player's record and the market value model's gap to Transfermarkt.
3. **Transfer fee:** permanent paid transfers of top-5 league players, from the last market value, the player's record and the buying club's league, scored against the baseline fee = last market value.

## Results

Each model was scored once on season 2025/26 after it was frozen ([report](reports/report.md)):

| Stage | Model | Test error | Baseline |
|---|---|---|---|
| Market value | Gradient boosting | typical error 25 % (log10 MAE 0.155) | lookup: 70 % (0.487) |
| Next update | Two-part boosting | direction right 56 %, log loss 0.857, next value typically 12.5 % off | unchanged: 28 %, 16.7 %; lookup: log loss 0.978 |
| Transfer fee | Gradient boosting | typical error 35 % (log10 MAE 0.233), summer 2025 | fee = last value: 37 % (0.270) |

On the test season the market value model is about 10 % below Transfermarkt on average and weaker for young and new players. The fee model mainly cuts large misses; contract length, probably the strongest driver of a fee, is not in the data.

The pipeline is meant to be rerun whenever new data is available, so predictions follow the current season.

## Quick start

Download the raw snapshot and the external sources, build the modelling dataset and check it:

```sh
curl -L --fail -o data/raw/transfermarkt_datasets.duckdb \
  https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb
export MARKET_VALUE_CONTACT="you@example.org"
.venv/bin/python -m market_value.sources
.venv/bin/python -m market_value.data
.venv/bin/python -m pytest
```

The external download takes at least four hours, almost all of it Wikipedia page views at the rate Wikimedia allows (the first full run took about 41 hours with interruptions); it needs a contact (email or URL) for its user agent and resumes where it stopped. `python -m market_value.data --snapshot-only` builds the dataset without them.

The builder writes `data/processed/valuations.parquet`: 90,362 valuations of 11,464 players (August 2014 to June 2026), each with features from the two years before the valuation date. Splitting is time-based: season 2025/26 is the test set, and the four seasons before it serve as expanding-window validation folds (see [usage](docs/usage.md)).

## Technologies

- Python 3.12
- DuckDB for building features from the raw snapshot
- requests and lxml for the external sources (Wikipedia, Wikidata, Wikimedia page views, GitHub)
- pandas, NumPy, PyArrow
- scikit-learn for the preprocessing pipelines and models
- matplotlib and Jupyter for the exploration notebook
- pytest and ruff

## Installation

```sh
python3.12 -m venv .venv
.venv/bin/pip install -r requirements.txt -e .
```

`requirements.txt` pins the versions the project was tested with; `pyproject.toml` declares the package and its looser requirements.

## Project structure

```
src/market_value/
  config.py     paths, league codes, window, season and test boundaries
  data.py       builds the dataset; every feature is taken from before the valuation date
  elo.py        club Elo ratings computed from the snapshot's games
  external.py   as-of features from the external sources
  preprocessing.py  model pipelines: gaps by cause, transforms, encoding, optional drift adjustment
  baseline.py   lookup baseline: median per league × position × age band
  evaluate.py   scores models in the season folds, writes reports/cv_results.*
  tuning.py     hyperparameter search and feature-group ablation in the season folds
  final_test.py scores the frozen models once on the test season, saves the chosen model
  forecast.py   forecast of the next update: pairs, leak-free gap, two-part model, target folds
  forecast_tuning.py  hyperparameter search for the forecast parts
  forecast_final_test.py  scores the frozen forecast once on the 2025/26 pairs
  interpret.py  feature-group importance, partial dependence, test errors per segment
  fees.py       transfer fees: transfer rows, baselines, season folds, one test run
  sources/      downloaders for transfers, Money League, awards and page views
  split.py      test split and expanding-window validation folds
tests/          split, Elo, external-feature, preprocessing, baseline, tuning, test-season, forecast and fee tests (synthetic) and leakage checks on the built dataset
data/
  raw/          original snapshot, never edited, not tracked
  external/     downloaded external sources, not tracked
  processed/    valuations.parquet, rebuilt by market_value.data, not tracked
docs/           decisions, usage, testing
notebooks/      exploration and feature analysis
reports/
  figures/
  cv_results.md season-fold scores of the baseline and the models
  report.md     project report: question, approach, results, limitations
  interpretation.md  what drives both models, where the market value model fails
  test_results.md  scores on the test season 2025/26
  forecast_*.md    next-update forecast: season folds, chances and sizes, gap by age, test results
  fee_*.md      transfer fees: season folds and test results
models/         fitted pipelines, not tracked
```

## Contributing

- Open an issue before starting work; one issue per deliverable.
- Branches: `<type>-#<issue-id>`, optionally with a short slug, e.g. `feature-#12-data-loader`. Types: `feature`, `fix`, `buildup`, `docs`, `refactor`, `chore`, `test`.
- Commits: `<type>-#<issue-id>: <imperative summary>`, e.g. `feature-#12: add data loader`.
- File and folder names use underscores; branch, label and repo names use hyphens.
- Add a CHANGELOG entry in the same pull request as the change.
- Raw data, models and credentials never go into git.

## License

[MIT](LICENSE)
