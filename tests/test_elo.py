"""Tests for the club Elo ratings on small synthetic schedules."""

import pandas as pd
import pytest

from market_value.elo import BASE_RATING, compute_ratings, goal_multiplier


def schedule(results: list[tuple[str, int, int, int, int]]) -> pd.DataFrame:
    """Build games from (date, home, away, home goals, away goals) in league ``L``."""
    return pd.DataFrame(
        [
            {
                "game_id": i,
                "date": pd.Timestamp(day),
                "competition_id": "L",
                "home_club_id": home,
                "away_club_id": away,
                "home_club_goals": hg,
                "away_club_goals": ag,
            }
            for i, (day, home, away, hg, ag) in enumerate(results)
        ]
    )


def test_goal_multiplier():
    assert goal_multiplier(0) == goal_multiplier(1) == 1.0
    assert goal_multiplier(-2) == 1.5
    assert goal_multiplier(4) == pytest.approx(15 / 8)


def test_winner_gains_what_loser_loses():
    out = compute_ratings(schedule([("2020-01-01", 1, 2, 2, 0)]))
    gain = out.home_elo_post[0] - out.home_elo_pre[0]
    loss = out.away_elo_pre[0] - out.away_elo_post[0]
    assert gain > 0
    assert gain == pytest.approx(loss)


def test_pre_game_ratings_ignore_later_games():
    base = [("2020-01-01", 1, 2, 1, 0), ("2020-01-08", 2, 3, 0, 0), ("2020-01-15", 1, 3, 3, 1)]
    changed = base[:2] + [("2020-01-15", 1, 3, 0, 5)]
    a, b = compute_ratings(schedule(base)), compute_ratings(schedule(changed))
    pd.testing.assert_frame_equal(a.iloc[:2], b.iloc[:2])
    assert a.home_elo_pre[2] == b.home_elo_pre[2]


def test_newcomer_starts_at_the_bottom_of_its_competition():
    games = [
        ("2020-01-01", 1, 2, 3, 0),
        ("2020-01-02", 3, 4, 3, 0),
        ("2020-01-03", 5, 6, 3, 0),
        ("2020-01-04", 7, 1, 0, 0),
    ]
    out = compute_ratings(schedule(games))
    lowest_three = sorted([*out.away_elo_post[:3], *out.home_elo_post[:3]])[:3]
    assert out.home_elo_pre[3] == pytest.approx(sum(lowest_three) / 3)
    assert out.home_elo_pre[0] == BASE_RATING


def test_burn_in_seeds_only_use_games_before_its_end():
    early = [("2020-01-01", 1, 2, 4, 0), ("2020-02-01", 2, 1, 0, 1)]
    late_a = early + [("2021-01-01", 1, 2, 0, 3)]
    late_b = early + [("2021-01-01", 1, 2, 5, 0)]
    cut = pd.Timestamp("2020-06-01")
    a = compute_ratings(schedule(late_a), burn_in_end=cut)
    b = compute_ratings(schedule(late_b), burn_in_end=cut)
    assert a.home_elo_pre[2] == b.home_elo_pre[2]
    assert a.home_elo_pre[0] != BASE_RATING
