"""Paths and constants shared by the dataset builder, the split and the models."""

from datetime import date
from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
RAW_DB = PROJECT_ROOT / "data" / "raw" / "transfermarkt_datasets.duckdb"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
EXTERNAL_DIR = PROJECT_ROOT / "data" / "external"
DATASET_PATH = PROCESSED_DIR / "valuations.parquet"

TOP5_LEAGUES = {
    "GB1": "Premier League",
    "ES1": "LaLiga",
    "IT1": "Serie A",
    "L1": "Bundesliga",
    "FR1": "Ligue 1",
}

# Features look back this many days from the valuation date (exclusive of the date itself).
WINDOW_DAYS = 365
# Form features also cover the year before the window, so the full lookback is two years
# (appearances start in July 2012, two years before START_DATE).
HISTORY_DAYS = 2 * WINDOW_DAYS
# First valuation date with a full window of top-5 matchday squads behind it (squads start in 2013/14).
START_DATE = date(2014, 8, 1)

# A season runs from 1 July to 30 June and is named by its starting year (2025 = 2025/26).
SEASON_START_MONTH = 7
# Valuations from this date on form the test set, which is evaluated once at the very end.
TEST_START = date(2025, 7, 1)
# Seasons immediately before the test period used as validation folds (expanding window).
N_VALIDATION_SEASONS = 4

RANDOM_STATE = 42

# Lineup positions (per game) mapped to the four position groups.
POSITION_GROUPS = {
    "Goalkeeper": "Goalkeeper",
    "Centre-Back": "Defender",
    "Left-Back": "Defender",
    "Right-Back": "Defender",
    "Sweeper": "Defender",
    "Defensive Midfield": "Midfield",
    "Central Midfield": "Midfield",
    "Attacking Midfield": "Midfield",
    "Left Midfield": "Midfield",
    "Right Midfield": "Midfield",
    "Left Winger": "Attack",
    "Right Winger": "Attack",
    "Centre-Forward": "Attack",
    "Second Striker": "Attack",
}

# Citizenships with free movement in the EU at the valuation date: EU member states (with French and
# Dutch overseas territories), the EEA and Switzerland. Players from the four UK nations count until
# the end of the Brexit transition period. Only the first citizenship is known, so dual nationals with
# an EU passport are missed.
EU_EEA_CITIZENSHIPS = {
    "Austria",
    "Belgium",
    "Bulgaria",
    "Croatia",
    "Cyprus",
    "Czech Republic",
    "Denmark",
    "Estonia",
    "Finland",
    "France",
    "Germany",
    "Greece",
    "Hungary",
    "Ireland",
    "Italy",
    "Latvia",
    "Lithuania",
    "Luxembourg",
    "Malta",
    "Netherlands",
    "Poland",
    "Portugal",
    "Romania",
    "Slovakia",
    "Slovenia",
    "Spain",
    "Sweden",
    "French Guiana",
    "Guadeloupe",
    "Martinique",
    "New Caledonia",
    "Neukaledonien",
    "Curacao",
    "Iceland",
    "Liechtenstein",
    "Norway",
    "Switzerland",
}
UK_NATIONS = {"England", "Scotland", "Wales", "Northern Ireland"}
BREXIT_TRANSITION_END = date(2021, 1, 1)
