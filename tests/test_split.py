from datetime import date

import numpy as np
import pandas as pd
import pytest

from market_value.split import fold_summary, season_folds, season_of, split_test


@pytest.fixture
def valuations() -> pd.DataFrame:
    """Two valuations per player and season (December and June) for seasons 2017/18 to 2025/26."""
    rows = []
    for season in range(2017, 2026):
        for player in range(season - 2017, season - 2017 + 5):
            rows.append({"player_id": player, "date": pd.Timestamp(season, 12, 15)})
            rows.append({"player_id": player, "date": pd.Timestamp(season + 1, 6, 15)})
    df = pd.DataFrame(rows).sample(frac=1, random_state=0).reset_index(drop=True)
    df["season"] = season_of(df["date"])
    return df


def test_season_starts_in_july():
    dates = pd.Series(pd.to_datetime(["2025-06-30", "2025-07-01", "2026-01-15"]))
    assert season_of(dates).tolist() == [2024, 2025, 2025]


def test_test_set_is_strictly_after_development(valuations):
    dev, test = split_test(valuations, test_start=date(2025, 7, 1))
    assert len(dev) + len(test) == len(valuations)
    assert dev.date.max() < pd.Timestamp("2025-07-01") <= test.date.min()
    assert set(test.season) == {2025}


def test_folds_train_only_on_the_past(valuations):
    dev, _ = split_test(valuations, test_start=date(2025, 7, 1))
    folds = season_folds(dev, n_folds=4)
    assert len(folds) == 4
    for train_idx, val_idx in folds:
        assert np.intersect1d(train_idx, val_idx).size == 0
        assert dev.date.iloc[train_idx].max() < dev.date.iloc[val_idx].min()
        assert len(set(dev.season.iloc[val_idx])) == 1


def test_folds_expand_and_cover_the_last_seasons(valuations):
    dev, _ = split_test(valuations, test_start=date(2025, 7, 1))
    folds = season_folds(dev, n_folds=4)
    assert [dev.season.iloc[v].iloc[0] for _, v in folds] == [2021, 2022, 2023, 2024]
    train_sizes = [len(t) for t, _ in folds]
    assert train_sizes == sorted(train_sizes)


def test_folds_reject_too_few_seasons(valuations):
    dev, _ = split_test(valuations, test_start=date(2019, 7, 1))
    with pytest.raises(ValueError):
        season_folds(dev, n_folds=4)


def test_fold_summary_counts_new_players(valuations):
    dev, _ = split_test(valuations, test_start=date(2025, 7, 1))
    summary = fold_summary(dev, season_folds(dev, n_folds=4))
    # Each season adds exactly one player who has never been seen before (1 of 5).
    assert summary.new_players_in_validation.tolist() == pytest.approx([0.2] * 4)
