"""Checks on the built dataset. Skipped until ``python -m market_value.data`` has been run."""

import pandas as pd
import pytest

from market_value.config import DATASET_PATH, START_DATE, TOP5_LEAGUES, WINDOW_DAYS

pytestmark = pytest.mark.skipif(not DATASET_PATH.exists(), reason="dataset not built yet")

EXCLUDED_COLUMNS = {
    "contract_expiration_date",
    "international_caps",
    "highest_market_value_in_eur",
    "market_value_in_eur",
    "current_club_id",
    "player_club_domestic_competition_id",
}


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_parquet(DATASET_PATH)


def test_no_feature_uses_the_valuation_date_or_later(df):
    assert (df.last_event_date < df.date).all()


def test_features_stay_inside_the_window(df):
    oldest_allowed = df.date - pd.Timedelta(days=WINDOW_DAYS)
    assert (df.last_event_date >= oldest_allowed).all()


def test_scrape_time_columns_are_absent(df):
    assert not EXCLUDED_COLUMNS & set(df.columns)


def test_one_row_per_player_and_date(df):
    assert not df.duplicated(["player_id", "date"]).any()


def test_population_and_target(df):
    assert df.date.min() >= pd.Timestamp(START_DATE)
    assert set(df.league) <= set(TOP5_LEAGUES)
    assert (df.value > 0).all()
    assert df.availability.dropna().between(0, 1).all()
