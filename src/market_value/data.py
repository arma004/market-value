"""Build the modelling dataset: one row per market valuation of a top-5 league player.

Every feature is computed from events strictly before the valuation date, so a row only contains
what was known when the valuation was published. Most features cover the last ``WINDOW_DAYS`` days;
form in the year before that reaches back ``HISTORY_DAYS`` days.

Run ``python -m market_value.data`` to write ``data/processed/valuations.parquet``.
"""

import argparse
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

from market_value.config import (
    BREXIT_TRANSITION_END,
    DATASET_PATH,
    EU_EEA_CITIZENSHIPS,
    HISTORY_DAYS,
    POSITION_GROUPS,
    RAW_DB,
    START_DATE,
    TOP5_LEAGUES,
    UK_NATIONS,
    WINDOW_DAYS,
)
from market_value.elo import compute_ratings
from market_value.external import (
    award_features,
    money_league_features,
    page_view_features,
    transfer_features,
)
from market_value.split import season_of

TOP5_SQL = "(" + ", ".join(f"'{code}'" for code in TOP5_LEAGUES) + ")"
LINEUP_POSITIONS_SQL = "(" + ", ".join(f"'{pos}'" for pos in POSITION_GROUPS) + ")"
WINDOW = f"INTERVAL {int(WINDOW_DAYS)} DAY"
HISTORY = f"INTERVAL {int(HISTORY_DAYS)} DAY"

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
    """
    CREATE TABLE club_games_top5_league AS
    SELECT league, date, home_club_id AS club_id FROM top5_games
    UNION ALL
    SELECT league, date, away_club_id FROM top5_games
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
           max(s.date) AS last_squad_date,
           min(s.date) AS first_squad_date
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
    # Competition groups for appearances: top-5 leagues, UEFA club competitions (with qualifiers),
    # domestic cups and super cups. National team tournaments are left out (see the decision log).
    f"""
    CREATE TABLE competition_groups AS
    SELECT competition_id,
           CASE WHEN competition_id IN {TOP5_SQL} THEN 'league'
                WHEN sub_type LIKE 'uefa%' AND type <> 'national_team_competition' THEN 'europe'
                WHEN type = 'domestic_cup' OR sub_type = 'domestic_super_cup' THEN 'cup'
                ELSE 'other' END AS comp_group
    FROM tm.competitions
    """,
    # Playing time and output: the last year (all competitions, top-5 leagues, Europe, cups) and the
    # year before it, so the model can see form and its trend.
    f"""
    CREATE TABLE performance AS
    WITH apps AS (
        SELECT a.*, coalesce(c.comp_group, 'other') AS comp_group
        FROM tm.appearances a LEFT JOIN competition_groups c USING (competition_id))
    SELECT p.player_id, p.date,
           coalesce(sum(a.minutes_played) FILTER (WHERE recent), 0) AS minutes,
           coalesce(sum(a.minutes_played) FILTER (WHERE recent AND comp_group = 'league'), 0)
               AS league_minutes,
           coalesce(sum(a.minutes_played) FILTER (WHERE recent AND comp_group = 'europe'), 0)
               AS europe_minutes,
           coalesce(sum(a.minutes_played) FILTER (WHERE recent AND a.competition_id = 'CL'), 0)
               AS champions_league_minutes,
           coalesce(sum(a.goals + a.assists) FILTER (WHERE recent AND comp_group = 'europe'), 0)
               AS europe_goal_contributions,
           coalesce(sum(a.minutes_played) FILTER (WHERE recent AND comp_group = 'cup'), 0) AS cup_minutes,
           coalesce(sum(a.goals) FILTER (WHERE recent), 0) AS goals,
           coalesce(sum(a.assists) FILTER (WHERE recent), 0) AS assists,
           coalesce(sum(a.yellow_cards) FILTER (WHERE recent), 0) AS yellow_cards,
           coalesce(sum(a.red_cards) FILTER (WHERE recent), 0) AS red_cards,
           coalesce(sum(a.minutes_played) FILTER (WHERE NOT recent), 0) AS prev_minutes,
           coalesce(sum(a.minutes_played) FILTER (WHERE NOT recent AND comp_group = 'league'), 0)
               AS prev_league_minutes,
           coalesce(sum(a.goals + a.assists) FILTER (WHERE NOT recent), 0) AS prev_goal_contributions,
           max(a.date) AS last_appearance_date,
           min(a.date) AS first_appearance_date
    FROM population p
    LEFT JOIN LATERAL (
        SELECT apps.*, apps.date >= p.date - {WINDOW} AS recent FROM apps
        WHERE apps.player_id = p.player_id AND apps.date < p.date AND apps.date >= p.date - {HISTORY}
    ) a ON true
    GROUP BY ALL
    """,
    # Coming on and being taken off in the last year, in all competitions.
    f"""
    CREATE TABLE substitutions AS
    WITH subs AS (
        SELECT player_in_id AS player_id, date, 'on' AS kind FROM tm.game_events
        WHERE type = 'Substitutions' AND player_in_id IS NOT NULL
        UNION ALL
        SELECT player_id, date, 'off' FROM tm.game_events WHERE type = 'Substitutions')
    SELECT p.player_id, p.date,
           count(*) FILTER (WHERE s.kind = 'on') AS subbed_on,
           count(*) FILTER (WHERE s.kind = 'off') AS subbed_off
    FROM population p
    JOIN subs s ON s.player_id = p.player_id AND s.date < p.date AND s.date >= p.date - {WINDOW}
    GROUP BY ALL
    """,
    # Top-5 league games of the clubs the player belonged to, counted only while the player belonged
    # to them, and whether the player was in the matchday squad. A club spell runs from the first to
    # the last squad with that club; the earliest spell starts at the window start and the latest runs
    # to the valuation date.
    f"""
    CREATE TABLE spell_games AS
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
        FROM ranked),
    squad_days AS (SELECT DISTINCT player_id, date AS game_date, club_id FROM squads_top5)
    SELECT b.player_id, b.date, g.date AS game_date,
           s.player_id IS NOT NULL AS in_squad
    FROM bounds b
    JOIN club_games_top5 g
      ON g.club_id = b.club_id AND g.date >= b.spell_start AND g.date < b.spell_end
    LEFT JOIN squad_days s
      ON s.player_id = b.player_id AND s.game_date = g.date AND s.club_id = b.club_id
    """,
    # Availability denominator and absences: club league games missed in a row (longest run, and
    # the run still going on at the valuation date) and games missed in the last 90 days.
    """
    CREATE TABLE availability AS
    WITH runs AS (
        SELECT *,
               row_number() OVER (PARTITION BY player_id, date ORDER BY game_date)
             - row_number() OVER (PARTITION BY player_id, date, in_squad ORDER BY game_date) AS run_id
        FROM spell_games),
    run_lengths AS (
        SELECT player_id, date, in_squad, run_id, count(*) AS games, max(game_date) AS run_end
        FROM runs GROUP BY ALL),
    last_game AS (
        SELECT player_id, date, max(game_date) AS last_game_date FROM spell_games GROUP BY ALL)
    SELECT r.player_id, r.date,
           sum(r.games) AS club_league_games,
           coalesce(max(r.games) FILTER (WHERE NOT r.in_squad), 0) AS longest_absence,
           coalesce(max(r.games) FILTER (WHERE NOT r.in_squad AND r.run_end = l.last_game_date), 0)
               AS current_absence
    FROM run_lengths r JOIN last_game l USING (player_id, date)
    GROUP BY ALL
    """,
    """
    CREATE TABLE recent_absences AS
    SELECT player_id, date,
           count(*) FILTER (WHERE NOT in_squad AND game_date >= date - INTERVAL 90 DAY) AS missed_last_90_days
    FROM spell_games GROUP BY ALL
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
    # League position of the current club after its last top-5 league game before the valuation.
    f"""
    CREATE TABLE club_position AS
    SELECT p.player_id, p.date, arg_max(cg.own_position, g.date) AS club_league_position
    FROM population p
    JOIN tm.club_games cg ON cg.club_id = p.club_id
    JOIN top5_games g ON g.game_id = cg.game_id AND g.date < p.date AND g.date >= p.date - {WINDOW}
    GROUP BY ALL
    """,
]

# Club games of all competitions except national team tournaments, rated with ``elo.compute_ratings``.
ELO_GAMES_QUERY = """
SELECT CAST(game_id AS INTEGER) AS game_id, date, competition_id, home_club_id, away_club_id,
       home_club_goals, away_club_goals
FROM tm.games
WHERE coalesce(competition_type, '') <> 'national_team_competition'
"""

# Features from the Elo table ``game_elo`` (registered from pandas before these run).
ELO_STEPS = [
    """
    CREATE TABLE club_elo_history AS
    SELECT home_club_id AS club_id, date, home_elo_post AS elo FROM game_elo
    UNION ALL
    SELECT away_club_id, date, away_elo_post FROM game_elo
    """,
    # Rating of the current club after its last game before the valuation date.
    f"""
    CREATE TABLE club_elo AS
    SELECT p.player_id, p.date, arg_max(h.elo, h.date) AS club_elo
    FROM population p
    JOIN club_elo_history h
      ON h.club_id = p.club_id AND h.date < p.date AND h.date >= p.date - {WINDOW}
    GROUP BY ALL
    """,
    # Level of the games the player played: pre-game rating of the opponent, weighted by minutes.
    # Only league and UEFA games count; cup opponents from lower divisions have no reliable rating.
    f"""
    CREATE TABLE opponent_elo AS
    SELECT p.player_id, p.date,
           sum(a.minutes_played * CASE WHEN a.player_club_id = g.home_club_id
                                       THEN g.away_elo_pre ELSE g.home_elo_pre END)
               / nullif(sum(a.minutes_played), 0) AS opponent_elo
    FROM population p
    JOIN tm.appearances a
      ON a.player_id = p.player_id AND a.date < p.date AND a.date >= p.date - {WINDOW}
         AND a.minutes_played > 0
    JOIN game_elo g ON g.game_id = a.game_id
    JOIN tm.competitions c ON c.competition_id = a.competition_id
    WHERE c.type = 'domestic_league'
       OR (c.sub_type LIKE 'uefa%' AND c.type <> 'national_team_competition')
    GROUP BY ALL
    """,
    # League strength: mean current rating of the clubs that played in the league in the window.
    f"""
    CREATE TABLE league_elo AS
    WITH keys AS (SELECT DISTINCT league, date FROM population),
    members AS (
        SELECT DISTINCT k.league, k.date, c.club_id
        FROM keys k
        JOIN club_games_top5_league c
          ON c.league = k.league AND c.date < k.date AND c.date >= k.date - {WINDOW}),
    latest AS (
        SELECT m.league, m.date, m.club_id, arg_max(h.elo, h.date) AS elo
        FROM members m
        JOIN club_elo_history h ON h.club_id = m.club_id AND h.date < m.date
        GROUP BY ALL)
    SELECT league, date, avg(elo) AS league_elo FROM latest GROUP BY ALL
    """,
]


FINAL_QUERY = """
SELECT p.player_id, p.date, p.value,
       p.league, p.club_id, p.n_clubs, p.sub_position,
       p.squad_games, p.starts,
       f.minutes, f.league_minutes, f.europe_minutes, f.champions_league_minutes,
       f.europe_goal_contributions, f.cup_minutes,
       f.goals, f.assists, f.yellow_cards, f.red_cards,
       coalesce(s.subbed_on, 0) AS subbed_on, coalesce(s.subbed_off, 0) AS subbed_off,
       f.prev_minutes, f.prev_league_minutes, f.prev_goal_contributions,
       f.minutes - f.prev_minutes AS minutes_trend,
       a.club_league_games, a.longest_absence, a.current_absence, ra.missed_last_90_days,
       least(p.squad_games / nullif(a.club_league_games, 0), 1.0) AS availability,
       c.club_ppg, cp.club_league_position, ce.club_elo, oe.opponent_elo, le.league_elo,
       date_diff('day', pl.date_of_birth, p.date) / 365.25 AS age,
       pl.foot, pl.height_in_cm, pl.country_of_citizenship,
       greatest(p.last_squad_date, coalesce(f.last_appearance_date, p.last_squad_date)) AS last_event_date,
       least(coalesce(f.first_appearance_date, p.first_squad_date), p.first_squad_date)
           AS first_event_date
FROM population p
JOIN performance f USING (player_id, date)
LEFT JOIN substitutions s USING (player_id, date)
LEFT JOIN availability a USING (player_id, date)
LEFT JOIN recent_absences ra USING (player_id, date)
LEFT JOIN club_strength c USING (player_id, date)
LEFT JOIN club_position cp USING (player_id, date)
LEFT JOIN club_elo ce USING (player_id, date)
LEFT JOIN opponent_elo oe USING (player_id, date)
LEFT JOIN league_elo le USING (league, date)
LEFT JOIN tm.players pl USING (player_id)
ORDER BY p.date, p.player_id
"""


def build_dataset(db_path: Path = RAW_DB, with_external: bool = True) -> pd.DataFrame:
    """Return one row per valuation in the modelling population, with as-of features.

    Parameters
    ----------
    db_path : Path
        Path to the raw DuckDB snapshot. It is attached read-only and never modified.
    with_external : bool
        Add features from the external sources in ``data/external/`` (see ``market_value.sources``).

    Returns
    -------
    pandas.DataFrame
        Columns: identifiers (``player_id``, ``date``, ``season``), the target (``value``,
        ``log_value``) and features computed from events strictly before ``date``.
        ``last_event_date`` and ``first_event_date`` bound the player events used for the row
        and exist for leakage checks.
    """
    con = duckdb.connect()
    con.execute(f"ATTACH '{Path(db_path).as_posix()}' AS tm (READ_ONLY)")
    for statement in STEPS:
        con.execute(statement)
    games = con.execute(ELO_GAMES_QUERY).df()
    game_elo = compute_ratings(games, burn_in_end=pd.Timestamp(START_DATE))
    con.register("game_elo_view", game_elo)
    con.execute("CREATE TABLE game_elo AS SELECT * FROM game_elo_view")
    for statement in ELO_STEPS:
        con.execute(statement)
    df = con.execute(FINAL_QUERY).df()
    if with_external:
        for build in (page_view_features, award_features, transfer_features, money_league_features):
            features = build(con)
            df = df.merge(features, on=["player_id", "date"], how="left")
    con.close()

    df["date"] = pd.to_datetime(df["date"])
    for column in ("last_event_date", "first_event_date"):
        df[column] = pd.to_datetime(df[column])
    df["season"] = season_of(df["date"])
    df["log_value"] = np.log10(df["value"])
    df["position"] = df["sub_position"].map(POSITION_GROUPS)
    df["league_name"] = df["league"].map(TOP5_LEAGUES)
    citizenship = df["country_of_citizenship"]
    eu = citizenship.isin(EU_EEA_CITIZENSHIPS) | (
        citizenship.isin(UK_NATIONS) & (df["date"] < pd.Timestamp(BREXIT_TRANSITION_END))
    )
    df["eu_citizen"] = eu.astype("boolean").mask(citizenship.isna())
    return df


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--db", type=Path, default=RAW_DB, help="raw DuckDB snapshot")
    parser.add_argument("--out", type=Path, default=DATASET_PATH, help="output parquet file")
    parser.add_argument("--snapshot-only", action="store_true", help="skip the external sources")
    args = parser.parse_args()

    df = build_dataset(args.db, with_external=not args.snapshot_only)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(args.out, index=False)
    print(
        f"{len(df):,} valuations of {df.player_id.nunique():,} players, "
        f"{df.date.min():%Y-%m-%d} to {df.date.max():%Y-%m-%d} -> {args.out}"
    )


if __name__ == "__main__":
    main()
