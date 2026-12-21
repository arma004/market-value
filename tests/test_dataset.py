"""Checks on the built dataset. Skipped until ``python -m market_value.data`` has been run."""

import pandas as pd
import pytest

from market_value.config import DATASET_PATH, HISTORY_DAYS, START_DATE, TOP5_LEAGUES

pytestmark = pytest.mark.skipif(not DATASET_PATH.exists(), reason="dataset not built yet")

EXCLUDED_COLUMNS = {
    "contract_expiration_date",
    "international_caps",
    "highest_market_value_in_eur",
    "market_value_in_eur",
    "current_club_id",
    "player_club_domestic_competition_id",
    # Transfers are only recorded for players still active in 2023 or later, so any feature built
    # from them reveals the future course of a career (see the decision log).
    "transfer_fee",
    "n_transfers",
    "last_paid_fee",
}


@pytest.fixture(scope="module")
def df() -> pd.DataFrame:
    return pd.read_parquet(DATASET_PATH)


def test_no_feature_uses_the_valuation_date_or_later(df):
    assert (df.last_event_date < df.date).all()


def test_features_stay_inside_the_lookback(df):
    oldest_allowed = df.date - pd.Timedelta(days=HISTORY_DAYS)
    assert (df.first_event_date >= oldest_allowed).all()
    assert (df.first_event_date <= df.last_event_date).all()


def test_scrape_time_columns_are_absent(df):
    assert not EXCLUDED_COLUMNS & set(df.columns)


def test_one_row_per_player_and_date(df):
    assert not df.duplicated(["player_id", "date"]).any()


def test_population_and_target(df):
    assert df.date.min() >= pd.Timestamp(START_DATE)
    assert set(df.league) <= set(TOP5_LEAGUES)
    assert (df.value > 0).all()
    assert df.availability.dropna().between(0, 1).all()


def test_minutes_by_competition_add_up(df):
    assert (df.champions_league_minutes <= df.europe_minutes).all()
    assert (df.league_minutes + df.europe_minutes + df.cup_minutes <= df.minutes).all()
    assert (df.minutes_trend == df.minutes - df.prev_minutes).all()


def test_club_league_position_is_a_table_rank(df):
    assert df.club_league_position.dropna().between(1, 20).all()


def test_absences_are_consistent(df):
    assert (df.current_absence <= df.longest_absence).all()
    assert (df.longest_absence <= df.club_league_games).all()
    assert (df.missed_last_90_days <= df.club_league_games).all()


def test_uk_players_lose_eu_status_after_brexit(df):
    england = df[df.country_of_citizenship == "England"]
    assert england.loc[england.date < "2021-01-01", "eu_citizen"].all()
    assert not england.loc[england.date >= "2021-01-01", "eu_citizen"].any()


def test_elo_features_are_plausible(df):
    assert df.club_elo.notna().all()
    assert df.league_elo.between(1300, 1800).all()
    assert df.opponent_elo.dropna().between(500, 2200).all()
