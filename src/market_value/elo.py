"""Club Elo ratings computed from the games in the snapshot.

Ratings are updated game by game in date order, so the rating a club has before a game only depends
on earlier games. Clubs keep their Transfermarkt ids, which avoids any name matching.

The update follows the World Football Elo formula: a home advantage is added to the home rating, and
the step size grows with the goal difference. A club seen for the first time starts at the average
of the three lowest ratings in its competition, because new clubs in a league are usually promoted
sides. Ratings from the first pass over the burn-in period (games before ``burn_in_end``) seed a
second pass, so early ratings are not all equal; the seeds only use games before ``burn_in_end``.
"""

import math

import numpy as np
import pandas as pd

BASE_RATING = 1500.0
K_FACTOR = 20.0
HOME_ADVANTAGE = 65.0
NEWCOMER_POOL = 3


def goal_multiplier(goal_difference: int) -> float:
    """Return the World Football Elo weight for a goal difference."""
    gd = abs(goal_difference)
    if gd <= 1:
        return 1.0
    if gd == 2:
        return 1.5
    return (11 + gd) / 8


def _run(games: pd.DataFrame, seeds: dict[int, float]) -> tuple[np.ndarray, np.ndarray, dict]:
    ratings: dict[int, float] = dict(seeds)
    by_competition: dict[str, set[int]] = {}
    home_pre = np.empty(len(games))
    away_pre = np.empty(len(games))

    for i, (home, away, comp, hg, ag) in enumerate(
        zip(
            games["home_club_id"].to_numpy(),
            games["away_club_id"].to_numpy(),
            games["competition_id"].to_numpy(),
            games["home_club_goals"].to_numpy(),
            games["away_club_goals"].to_numpy(),
            strict=True,
        )
    ):
        members = by_competition.setdefault(comp, set())
        for club in (home, away):
            if club not in ratings:
                known = sorted(ratings[c] for c in members if c in ratings)
                pool = known[:NEWCOMER_POOL]
                ratings[club] = sum(pool) / len(pool) if pool else BASE_RATING
            members.add(club)

        rh, ra = ratings[home], ratings[away]
        home_pre[i], away_pre[i] = rh, ra
        expected = 1.0 / (1.0 + math.pow(10.0, -(rh + HOME_ADVANTAGE - ra) / 400.0))
        result = 1.0 if hg > ag else 0.5 if hg == ag else 0.0
        delta = K_FACTOR * goal_multiplier(int(hg - ag)) * (result - expected)
        ratings[home] = rh + delta
        ratings[away] = ra - delta

    return home_pre, away_pre, ratings


def compute_ratings(games: pd.DataFrame, burn_in_end: pd.Timestamp | None = None) -> pd.DataFrame:
    """Rate every club before and after each game.

    Parameters
    ----------
    games : pandas.DataFrame
        Columns ``game_id``, ``date``, ``competition_id``, ``home_club_id``, ``away_club_id``,
        ``home_club_goals``, ``away_club_goals``.
    burn_in_end : pandas.Timestamp, optional
        If given, a first pass over the games before this date provides the starting ratings for
        the final pass. It must not be later than the first date the ratings are used for.

    Returns
    -------
    pandas.DataFrame
        One row per game with ``home_elo_pre``, ``away_elo_pre``, ``home_elo_post`` and
        ``away_elo_post``.
    """
    games = games.sort_values(["date", "game_id"], kind="stable").reset_index(drop=True)
    seeds: dict[int, float] = {}
    if burn_in_end is not None:
        _, _, seeds = _run(games[games["date"] < burn_in_end], {})

    home_pre, away_pre, _ = _run(games, seeds)
    out = games[["game_id", "date", "home_club_id", "away_club_id"]].copy()
    out["home_elo_pre"] = home_pre
    out["away_elo_pre"] = away_pre

    expected = 1.0 / (1.0 + np.power(10.0, -(home_pre + HOME_ADVANTAGE - away_pre) / 400.0))
    hg, ag = games["home_club_goals"].to_numpy(), games["away_club_goals"].to_numpy()
    result = np.where(hg > ag, 1.0, np.where(hg == ag, 0.5, 0.0))
    weight = np.array([goal_multiplier(int(d)) for d in hg - ag])
    delta = K_FACTOR * weight * (result - expected)
    out["home_elo_post"] = home_pre + delta
    out["away_elo_post"] = away_pre - delta
    return out
