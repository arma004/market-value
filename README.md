# market-value

Estimates the market value and transfer fee of players in Europe's top-5 football leagues from their profile and on-pitch record.

| | |
|---|---|
| [🧠 Technical decisions](docs/decisions.md) | Problem framing, data source and trade-offs |
| [🗂️ Data](data/README.md) | Source, licence, download and columns excluded from modelling |
| [📊 Data exploration](notebooks/01_data_exploration.ipynb) | Population, target, time structure, feature signals and modelling implications |

## Description

Market values for players in the Premier League, LaLiga, Serie A, Bundesliga and Ligue 1 are published as expert and crowd estimates. This project models them from information that is known about a player at a given date: age, position, physical profile, league, club strength, minutes, goals and assists. Past valuations are deliberately left out, so the model explains value instead of tracking it, and large gaps between estimate and listed value point to players worth a closer look.

The work runs in two stages:

1. **Market value:** one row per player and cut-off date, scored against a lookup baseline (median value per league × position × age band).
2. **Transfer fee:** completed transfers, scored against the baseline fee = market value at the time of transfer.

The pipeline is meant to be rerun whenever new data is available, so predictions follow the current season.

## Quick start

Download the raw data snapshot and verify it:

```sh
curl -L --fail -o data/raw/transfermarkt_datasets.duckdb \
  https://pub-e682421888d945d684bcae8890b0ec20.r2.dev/data/transfermarkt-datasets.duckdb
shasum -a 256 data/raw/transfermarkt_datasets.duckdb
```

## Technologies

- Python
- DuckDB for querying the raw snapshot
- pandas, NumPy
- matplotlib and Jupyter for the exploration notebook

## Installation

```sh
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_exploration.ipynb
```

The last step reruns the exploration on the downloaded snapshot (a few seconds).

## Project structure

```
data/
  raw/          original snapshot, never edited, not tracked
  interim/      intermediate tables
  processed/    model-ready tables
docs/
  decisions.md  decision log
models/         fitted pipelines, not tracked
notebooks/      exploration and analysis
reports/
  figures/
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
