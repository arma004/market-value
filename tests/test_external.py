"""As-of logic of the external features on small synthetic tables."""

import duckdb
import pandas as pd
import pytest

from market_value.external import (
    award_features,
    money_league_features,
    page_view_features,
    transfer_features,
)


@pytest.fixture
def con():
    con = duckdb.connect()
    population = pd.DataFrame(
        {
            "player_id": [1, 1, 2, 2],
            "date": pd.to_datetime(["2015-06-01", "2017-01-15", "2017-01-15", "2018-12-20"]),
            "league": ["GB1", "GB1", "IT1", "IT1"],
        }
    )
    con.register("population_df", population)
    con.execute("CREATE TABLE population AS SELECT * FROM population_df")
    yield con
    con.close()


def test_page_views_use_complete_months_before_the_valuation(con, tmp_path):
    months = pd.date_range("2015-07-01", "2017-01-01", freq="MS")
    views = pd.DataFrame({"player_id": 1, "lang": "en", "month": months, "views": 10})
    path = tmp_path / "views.parquet"
    views.to_parquet(path)
    out = page_view_features(con, path).set_index(["player_id", "date"]).sort_index()
    row = out.loc[(1, pd.Timestamp("2017-01-15"))]
    assert row.page_views_12m == 120  # January 2017 itself is excluded
    assert row.page_views_3m == 30
    assert pd.isna(out.loc[(1, pd.Timestamp("2015-06-01"))].page_views_12m)  # before July 2015
    assert out.loc[(2, pd.Timestamp("2017-01-15"))].page_views_12m == 0


def test_award_features_only_see_announced_editions(con):
    awards = pd.DataFrame(
        {
            "award": ["ballon_dor", "ballon_dor", "ballon_dor", "player_of_the_month"],
            "edition": ["2016", "2016", "2018", "GB1 2016-11"],
            "date": pd.to_datetime(["2016-12-12", "2016-12-12", "2018-12-03", "2017-01-01"]),
            "player_id": [1, 3, 2, 1],
            "rank": [3, 1, 30, None],
            "league": [None, None, None, "GB1"],
        }
    )
    out = award_features(con, awards).set_index(["player_id", "date"]).sort_index()

    early = out.loc[(1, pd.Timestamp("2015-06-01"))]
    assert pd.isna(early.ballon_dor_points)  # no edition announced yet
    assert pd.isna(early.ballon_dor_years_since)

    later = out.loc[(1, pd.Timestamp("2017-01-15"))]
    assert later.ballon_dor_points == 28  # 30 + 1 - 3
    assert later.ballon_dor_count == 1
    assert later.player_of_the_month_points == 1  # announced 2017-01-01, before the valuation

    other = out.loc[(2, pd.Timestamp("2017-01-15"))]
    assert other.ballon_dor_points == 0  # edition known, player not on the list
    assert pd.isna(other.player_of_the_month_points)  # no monthly award in IT1 yet

    assert out.loc[(2, pd.Timestamp("2018-12-20"))].ballon_dor_points == 1


def test_money_league_uses_the_latest_published_edition(con):
    table = pd.DataFrame(
        {
            "season": [2014, 2014, 2015],
            "known_from": pd.to_datetime(["2016-02-01", "2016-02-01", "2017-02-01"]),
            "rank": [1, 2, 1],
            "club_id": [10, 20, 20],
            "revenue_m": [500.0, 400.0, 600.0],
            "league": ["GB1", "GB1", "GB1"],
        }
    )
    con.execute("ALTER TABLE population ADD COLUMN club_id INTEGER DEFAULT 20")
    out = money_league_features(con, table).set_index(["player_id", "date"]).sort_index()
    assert pd.isna(out.loc[(1, pd.Timestamp("2015-06-01"))].club_revenue_rank)  # nothing published
    row = out.loc[(1, pd.Timestamp("2017-01-15"))]  # 2015/16 edition not out until February 2017
    assert row.club_revenue_rank == 2
    assert row.club_revenue_m == 400
    assert row.league_top_revenue_m == 900
    assert row.market_index_m == 900
    serie_a = out.loc[(2, pd.Timestamp("2017-01-15"))]
    assert serie_a.league_top_revenue_m == 0


def test_transfers_count_only_after_their_window_closed(con, tmp_path):
    moves = pd.DataFrame(
        {
            "player_id": [1, 1, 1],
            "season": [2014, 2016, 2016],
            "window": ["summer", "summer", "winter"],
            "dealing_club": ["Club A", "Club B", "Retired"],
            "fee": [5e6, 0.0, 0.0],
            "is_loan": [False, True, False],
            "known_from": pd.to_datetime(["2014-09-15", "2016-09-15", "2017-02-15"]),
        }
    )
    path = tmp_path / "transfers.parquet"
    moves.to_parquet(path)
    out = transfer_features(con, path).set_index(["player_id", "date"]).sort_index()
    assert out.loc[(1, pd.Timestamp("2015-06-01"))].n_transfers == 1
    row = out.loc[(1, pd.Timestamp("2017-01-15"))]
    assert row.n_transfers == 2  # the loan counts, the retirement row does not
    assert row.last_paid_fee == 5e6  # loans never count as paid fees
    days = (pd.Timestamp("2017-01-15") - pd.Timestamp("2016-09-15")).days
    assert row.years_since_transfer == pytest.approx(days / 365.25)
    assert out.loc[(2, pd.Timestamp("2017-01-15"))].n_transfers == 0
