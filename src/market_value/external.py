"""As-of features from external sources, joined to the population table of the dataset builder.

Every function takes a DuckDB connection that holds ``population`` (player_id, date, league) and
returns one row per valuation. Only information published before the valuation date is used.
"""

from pathlib import Path

import duckdb
import pandas as pd

from market_value.sources import awards as awards_source
from market_value.sources import money_league as money_league_source
from market_value.sources import pageviews as pageviews_source
from market_value.sources import transfers as transfers_source

PAGE_VIEWS_START = pageviews_source.FIRST_MONTH


def _require(path: Path, module: str) -> Path:
    if not path.exists():
        raise FileNotFoundError(f"{path} is missing; run `python -m {module}` first")
    return path


def page_view_features(con: duckdb.DuckDBPyConnection, path: Path | None = None) -> pd.DataFrame:
    """English plus German Wikipedia views in the 3 and 12 complete months before the valuation.

    Months are counted only if they ended before the valuation month started. Windows reaching back
    before July 2015, when the page view statistics begin, are NaN.
    """
    path = _require(path or pageviews_source.VIEWS_PATH, "market_value.sources.pageviews")
    con.execute(f"CREATE OR REPLACE TEMP VIEW page_views_raw AS SELECT * FROM '{path.as_posix()}'")
    return con.execute(
        f"""
        WITH keys AS (SELECT player_id, date, date_trunc('month', date) AS month FROM population),
        views AS (SELECT player_id, month, sum(views) AS views FROM page_views_raw GROUP BY ALL)
        SELECT k.player_id, k.date,
               CASE WHEN k.month - INTERVAL 12 MONTH >= DATE '{PAGE_VIEWS_START}'
                    THEN coalesce(sum(v.views), 0) END AS page_views_12m,
               CASE WHEN k.month - INTERVAL 3 MONTH >= DATE '{PAGE_VIEWS_START}'
                    THEN coalesce(sum(v.views) FILTER (WHERE v.month >= k.month - INTERVAL 3 MONTH), 0)
                    END AS page_views_3m
        FROM keys k
        LEFT JOIN views v
          ON v.player_id = k.player_id AND v.month < k.month AND v.month >= k.month - INTERVAL 12 MONTH
        GROUP BY k.player_id, k.date, k.month
        """
    ).df()


def award_features(con: duckdb.DuckDBPyConnection, awards: pd.DataFrame | None = None) -> pd.DataFrame:
    """Three features per award: points, count and years since the latest mention.

    - ``<award>_points``: score in the latest edition announced before the valuation
      (ranked awards: places + 1 - rank, lists: 1, absent: 0); for league awards the number of
      wins announced in the last 365 days.
    - ``<award>_count``: mentions announced before the valuation over the whole career.
    - ``<award>_years_since``: years since the latest mention; NaN if never mentioned.

    Points and count are NaN when the award did not exist yet at the valuation date (for league
    awards: not yet in the player's league), so a missing value depends only on the calendar.
    """
    if awards is None:
        awards = pd.read_csv(
            _require(awards_source.AWARDS_PATH, "market_value.sources.awards"), parse_dates=["date"]
        )
    awards = awards.copy()
    if "league" not in awards:
        awards["league"] = None
    places = awards["award"].map({a: p for a, (_, p) in awards_source.AWARDS.items()})
    awards["score"] = (places + 1 - awards["rank"]).clip(lower=1).fillna(1.0)
    con.register("awards_raw", awards)

    out = con.execute("SELECT player_id, date FROM population").df()
    for award, (kind, _) in awards_source.AWARDS.items():
        if not (awards["award"] == award).any():
            continue
        if kind == "league":
            sql = f"""
            WITH e AS (SELECT * FROM awards_raw WHERE award = '{award}' AND player_id IS NOT NULL),
            first AS (SELECT league, min(date) AS first_date FROM awards_raw
                      WHERE award = '{award}' GROUP BY ALL)
            SELECT p.player_id, p.date,
                   CASE WHEN f.first_date < p.date
                        THEN count(e.date) FILTER (WHERE e.date >= p.date - INTERVAL 365 DAY) END
                       AS {award}_points,
                   CASE WHEN f.first_date < p.date THEN count(e.date) END AS {award}_count,
                   date_diff('day', max(e.date), p.date) / 365.25 AS {award}_years_since
            FROM population p
            LEFT JOIN first f ON f.league = p.league
            LEFT JOIN e ON e.player_id = p.player_id AND e.date < p.date
            GROUP BY p.player_id, p.date, f.first_date
            """
        else:
            sql = f"""
            WITH e AS (SELECT * FROM awards_raw WHERE award = '{award}' AND player_id IS NOT NULL),
            editions AS (SELECT DISTINCT date FROM awards_raw WHERE award = '{award}'),
            latest AS (SELECT p.player_id, p.date, max(x.date) AS latest
                       FROM population p JOIN editions x ON x.date < p.date GROUP BY ALL)
            SELECT p.player_id, p.date,
                   CASE WHEN l.latest IS NOT NULL
                        THEN coalesce(max(e.score) FILTER (WHERE e.date = l.latest), 0) END
                       AS {award}_points,
                   CASE WHEN l.latest IS NOT NULL THEN count(e.date) END AS {award}_count,
                   date_diff('day', max(e.date), p.date) / 365.25 AS {award}_years_since
            FROM population p
            LEFT JOIN latest l USING (player_id, date)
            LEFT JOIN e ON e.player_id = p.player_id AND e.date < p.date
            GROUP BY p.player_id, p.date, l.latest
            """
        out = out.merge(con.execute(sql).df(), on=["player_id", "date"], how="left")
    con.unregister("awards_raw")
    return out


def transfer_features(con: duckdb.DuckDBPyConnection, path: Path | None = None) -> pd.DataFrame:
    """Transfer history known before the valuation date (end of each move's transfer window).

    ``n_transfers`` counts moves between clubs (loans included, retirements excluded);
    ``last_paid_fee`` and ``max_paid_fee`` use permanent moves with a fee above zero;
    ``years_since_transfer`` is NaN for players without a recorded move.
    """
    path = _require(path or transfers_source.TRANSFERS_PATH, "market_value.sources.transfers")
    con.execute(
        f"""CREATE OR REPLACE TEMP VIEW transfers_raw AS SELECT * FROM '{path.as_posix()}'
            WHERE dealing_club NOT IN ('Retired', 'Career break')"""
    )
    return con.execute(
        """
        SELECT p.player_id, p.date,
               count(t.known_from) AS n_transfers,
               arg_max(t.fee, t.known_from) FILTER (WHERE t.fee > 0 AND NOT t.is_loan) AS last_paid_fee,
               max(t.fee) FILTER (WHERE t.fee > 0 AND NOT t.is_loan) AS max_paid_fee,
               date_diff('day', max(t.known_from), p.date) / 365.25 AS years_since_transfer
        FROM population p
        LEFT JOIN transfers_raw t ON t.player_id = p.player_id AND t.known_from < p.date
        GROUP BY p.player_id, p.date
        """
    ).df()


def money_league_features(con: duckdb.DuckDBPyConnection, table: pd.DataFrame | None = None) -> pd.DataFrame:
    """Club and league revenue from the latest Deloitte Money League published before the valuation.

    ``club_revenue_rank`` is the club's rank (31 if not among the top 30), ``club_revenue_m`` its
    revenue in € million (NaN if not listed) and ``league_top_revenue_m`` the summed revenue of the
    league's clubs in the top 30. ``market_index_m`` is the summed revenue of the whole top 30, the
    market index used to take the drift out of the target.
    """
    if table is None:
        table = pd.read_csv(
            _require(money_league_source.MONEY_LEAGUE_PATH, "market_value.sources.money_league"),
            parse_dates=["known_from"],
        )
    con.register("money_raw", table[table["rank"] <= money_league_source.PLACES])
    out = con.execute(
        """
        WITH editions AS (SELECT DISTINCT known_from FROM money_raw),
        latest AS (SELECT p.player_id, p.date, max(e.known_from) AS known_from
                   FROM population p JOIN editions e ON e.known_from < p.date GROUP BY ALL),
        leagues AS (SELECT known_from, league, sum(revenue_m) AS revenue FROM money_raw
                    WHERE league IS NOT NULL GROUP BY ALL),
        totals AS (SELECT known_from, sum(revenue_m) AS revenue FROM money_raw GROUP BY ALL)
        SELECT p.player_id, p.date,
               CASE WHEN l.known_from IS NOT NULL THEN coalesce(c.rank, 31) END AS club_revenue_rank,
               c.revenue_m AS club_revenue_m,
               CASE WHEN l.known_from IS NOT NULL THEN coalesce(g.revenue, 0) END AS league_top_revenue_m,
               t.revenue AS market_index_m
        FROM population p
        LEFT JOIN latest l USING (player_id, date)
        LEFT JOIN money_raw c ON c.known_from = l.known_from AND c.club_id = p.club_id
        LEFT JOIN leagues g ON g.known_from = l.known_from AND g.league = p.league
        LEFT JOIN totals t ON t.known_from = l.known_from
        """
    ).df()
    con.unregister("money_raw")
    return out
