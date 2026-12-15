"""Build the modelling dataset: one row per market valuation of a top-5 league player.

Every feature is computed from events strictly before the valuation date, inside a window of
``WINDOW_DAYS`` days, so a row only contains what was known when the valuation was published.

Run ``python -m market_value.data`` to write ``data/processed/valuations.parquet``.
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from market_value.config import (
    DATASET_PATH,
    POSITION_GROUPS,
    RAW_DB,
    START_DATE,
    TOP5_LEAGUES,
    WINDOW_DAYS,
)
from market_value.split import season_of

TOP5_SQL = "(" + ", ".join(f"'{code}'" for code in TOP5_LEAGUES) + ")"
LINEUP_POSITIONS_SQL = "(" + ", ".join(f"'{pos}'" for pos in POSITION_GROUPS) + ")"
WINDOW = f"INTERVAL {int(WINDOW_DAYS)} DAY"

# Each statement creates one intermediate table; together they form the feature pipeline.
STEPS = [
    # Top-5 league games with the points each side earned.
    f"""
    CREATE TABLE top5_games AS
    SELECT CAST(game_id AS INTEGER) AS game_id, date, competition_id AS league,
           home_club_id, away_club_id, home_club_goals, away_club_goals
    FROM tm.games
    WHERE competition_id IN {TOP5_SQL}
    """,
    """
    CREATE TABLE club_games_top5 AS
    SELECT date, home_club_id AS club_id,
           CASE WHEN home_club_goals > away_club_goals THEN 3
                WHEN home_club_goals = away_club_goals THEN 1 ELSE 0 END AS points
    FROM top5_games
    UNION ALL
    SELECT date, away_club_id,
           CASE WHEN away_club_goals > home_club_goals THEN 3
                WHEN away_club_goals = home_club_goals THEN 1 ELSE 0 END
    FROM top5_games
    """,
    # Matchday squads (starting XI and bench) in top-5 league games, and in any competition.
    """
    CREATE TABLE squads_top5 AS
    SELECT l.player_id, l.date, l.club_id, g.league, l.type, l.position
    FROM tm.game_lineups l
    JOIN top5_games g ON g.game_id = l.game_id
    """,
    """
    CREATE TABLE squads_all AS
    SELECT player_id, date, club_id FROM tm.game_lineups
    """,
    # Valuations with at least one top-5 league squad in the window. League, club and position
    # come from the squads themselves, so they reflect the situation at that time.
    f"""
    CREATE TABLE candidates AS
    SELECT v.player_id, v.date, v.market_value_in_eur AS value,
           count(*) AS squad_games,
           count(*) FILTER (WHERE s.type = 'starting_lineup') AS starts,
           arg_max(s.league, s.date) AS league,
           arg_max(s.club_id, s.date) AS club_id,
           count(DISTINCT s.club_id) AS n_clubs,
           mode(s.position) FILTER (WHERE s.position IN {LINEUP_POSITIONS_SQL}) AS sub_position,
           max(s.date) AS last_squad_date
    FROM tm.player_valuations v
    JOIN squads_top5 s
      ON s.player_id = v.player_id AND s.date < v.date AND s.date >= v.date - {WINDOW}
    WHERE v.date >= DATE '{START_DATE.isoformat()}' AND v.market_value_in_eur > 0
    GROUP BY ALL
    """,
    # Keep a valuation only if the player's most recent squad in any competition is with the same
    # club; otherwise the player has already left the top-5 leagues or is on loan elsewhere.
    f"""
    CREATE TABLE population AS
    WITH last_any AS (
        SELECT c.player_id, c.date, arg_max(a.club_id, a.date) AS last_club_any
        FROM candidates c
        JOIN squads_all a
          ON a.player_id = c.player_id AND a.date < c.date AND a.date >= c.date - {WINDOW}
        GROUP BY ALL)
    SELECT c.* FROM candidates c JOIN last_any l USING (player_id, date)
    WHERE l.last_club_any = c.club_id
    """,
    # Playing time and output in all competitions and in top-5 league games.
    f"""
    CREATE TABLE performance AS
    SELECT p.player_id, p.date,
           coalesce(sum(a.minutes_played), 0) AS minutes,
           coalesce(sum(a.minutes_played) FILTER (WHERE a.competition_id IN {TOP5_SQL}), 0)
               AS league_minutes,
           coalesce(sum(a.goals), 0) AS goals,
           coalesce(sum(a.assists), 0) AS assists,
           coalesce(sum(a.yellow_cards), 0) AS yellow_cards,
           coalesce(sum(a.red_cards), 0) AS red_cards,
           max(a.date) AS last_appearance_date
    FROM population p
    LEFT JOIN tm.appearances a
      ON a.player_id = p.player_id AND a.date < p.date AND a.date >= p.date - {WINDOW}
    GROUP BY ALL
    """,
    # Availability denominator: top-5 league games of the clubs the player belonged to, counted
    # only while the player belonged to them. A club spell runs from the first to the last squad with that
    # club; the earliest spell starts at the window start and the latest runs to the valuation date.
    f"""
    CREATE TABLE availability AS
    WITH spells AS (
        SELECT p.player_id, p.date, a.club_id, min(a.date) AS first_squad, max(a.date) AS last_squad
        FROM population p
        JOIN squads_all a
          ON a.player_id = p.player_id AND a.date < p.date AND a.date >= p.date - {WINDOW}
        GROUP BY ALL),
    ranked AS (
        SELECT *,
               row_number() OVER (PARTITION BY player_id, date ORDER BY first_squad) AS rank_first,
               row_number() OVER (PARTITION BY player_id, date ORDER BY last_squad DESC) AS rank_last
        FROM spells),
    bounds AS (
        SELECT player_id, date, club_id,
               CASE WHEN rank_first = 1 THEN date - {WINDOW} ELSE first_squad END AS spell_start,
               CASE WHEN rank_last = 1 THEN date ELSE last_squad + INTERVAL 1 DAY END AS spell_end
        FROM ranked)
    SELECT b.player_id, b.date, count(g.date) AS club_league_games
    FROM bounds b
    JOIN club_games_top5 g
      ON g.club_id = b.club_id AND g.date >= b.spell_start AND g.date < b.spell_end
    GROUP BY ALL
    """,
    # Strength of the current club: points per top-5 league game in the window.
    f"""
    CREATE TABLE club_strength AS
    SELECT p.player_id, p.date, avg(g.points) AS club_ppg
    FROM population p
    JOIN club_games_top5 g
      ON g.club_id = p.club_id AND g.date < p.date AND g.date >= p.date - {WINDOW}
    GROUP BY ALL
    """,
]

FINAL_QUERY = """
SELECT p.player_id, p.date, p.value,
       p.league, p.club_id, p.n_clubs, p.sub_position,
       p.squad_games, p.starts,
       f.minutes, f.league_minutes, f.goals, f.assists, f.yellow_cards, f.red_cards,
       a.club_league_games,
       least(p.squad_games / nullif(a.club_league_games, 0), 1.0) AS availability,
       c.club_ppg,
       date_diff('day', pl.date_of_birth, p.date) / 365.25 AS age,
       pl.foot, pl.height_in_cm, pl.country_of_citizenship,
       greatest(p.last_squad_date, coalesce(f.last_appearance_date, p.last_squad_date)) AS last_event_date
FROM population p
JOIN performance f USING (player_id, date)
LEFT JOIN availability a USING (player_id, date)
LEFT JOIN club_strength c USING (player_id, date)
LEFT JOIN tm.players pl USING (player_id)
ORDER BY p.date, p.player_id
"""


def build_dataset(db_path: Path = RAW_DB) -> pd.DataFrame:
    """Return one row per valuation in the modelling population, with as-of features.

    Parameters
    ----------
    db_path : Path
        Path to the raw DuckDB snapshot. It is attached read-only and never modified.

    Returns
    -------
    pandas.DataFrame
        Columns: identifiers (``player_id``, ``date``, ``season``), the target (``value``,
        ``log_value``) and features computed from events strictly before ``date``.
        ``last_event_date`` is the latest event used for the row and exists for leakage checks.
    """
    con = duckdb.connect()
    con.execute(f"ATTACH '{Path(db_path).as_posix()}' AS tm (READ_ONLY)")
    for statement in STEPS:
        con.execute(statement)
    df = con.execute(FINAL_QUERY).df()
    con.close()

    df["date"] = pd.to_datetime(df["date"])
    df["last_event_date"] = pd.to_datetime(df["last_event_date"])
    df["season"] = season_of(df["date"])
    df["log_value"] = np.log10(df["value"])
    df["position"] = df["sub_position"].map(POSITION_GROUPS)
    df["league_name"] = df["league"].map(TOP5_LEAGUES)
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=RAW_DB, help="raw DuckDB snapshot")
    parser.add_argument("--out", type=Path, default=DATASET_PATH, help="output parquet file")
    args = parser.parse_args()

    df = build_dataset(args.db)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(
        f"{len(df):,} valuations of {df.player_id.nunique():,} players, "
        f"{df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d} -> {args.out}"
    )


if __name__ == "__main__":
    main()
