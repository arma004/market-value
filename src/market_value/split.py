"""Time-based split: a held-out test season and expanding-window validation folds.

Rows are repeated valuations of the same players and values drift upwards over time, so a shuffled
split would score the model on near-copies of training rows. Every split here trains on the past
and evaluates on a later period, as the model is used in practice.
"""

from datetime import date

import numpy as np
import pandas as pd

from market_value.config import N_VALIDATION_SEASONS, SEASON_START_MONTH, TEST_START


def season_of(dates: pd.Series) -> pd.Series:
    """Return the season of each date, named by its starting year (2025 = 2025/26).

    Parameters
    ----------
    dates : pandas.Series
        Datetime values.

    Returns
    -------
    pandas.Series
        Integer season start years.
    """
    dates = pd.to_datetime(dates)
    return (dates.dt.year - (dates.dt.month < SEASON_START_MONTH)).astype(int)


def split_test(df: pd.DataFrame, test_start: date = TEST_START) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split rows into a development set (before ``test_start``) and the test set.

    Parameters
    ----------
    df : pandas.DataFrame
        Dataset with a ``date`` column.
    test_start : datetime.date
        First valuation date of the test period.

    Returns
    -------
    tuple of pandas.DataFrame
        ``(development, test)``, each with a fresh 0-based index.
    """
    is_test = pd.to_datetime(df["date"]) >= pd.Timestamp(test_start)
    return df.loc[~is_test].reset_index(drop=True), df.loc[is_test].reset_index(drop=True)


def season_folds(
    df: pd.DataFrame, n_folds: int = N_VALIDATION_SEASONS
) -> list[tuple[np.ndarray, np.ndarray]]:
    """Expanding-window folds: train on all seasons before *s*, validate on season *s*.

    The last ``n_folds`` seasons in ``df`` are used as validation seasons, oldest first. The
    result can be passed as ``cv=`` to scikit-learn's ``cross_validate`` or search classes.

    Parameters
    ----------
    df : pandas.DataFrame
        Development set with a ``season`` column. Pass the development set only, never the
        test set.
    n_folds : int
        Number of validation seasons.

    Returns
    -------
    list of tuple of numpy.ndarray
        ``(train_positions, validation_positions)`` per fold, as positional indices into ``df``.
    """
    seasons = np.sort(df["season"].unique())
    if len(seasons) <= n_folds:
        raise ValueError(f"need more than {n_folds} seasons, got {len(seasons)}")
    season = df["season"].to_numpy()
    return [(np.flatnonzero(season < s), np.flatnonzero(season == s)) for s in seasons[-n_folds:]]


def fold_summary(df: pd.DataFrame, folds: list[tuple[np.ndarray, np.ndarray]]) -> pd.DataFrame:
    """Describe each fold: seasons, row counts, and how many validation players are new.

    A validation player is "new" if the player has no row in that fold's training part.
    """
    rows = []
    for train_idx, val_idx in folds:
        train, val = df.iloc[train_idx], df.iloc[val_idx]
        rows.append(
            {
                "train_seasons": f"{train.season.min()}–{train.season.max()}",
                "validation_season": f"{val.season.iloc[0]}/{(val.season.iloc[0] + 1) % 100:02d}",
                "train_rows": len(train),
                "validation_rows": len(val),
                "validation_share": len(val) / (len(train) + len(val)),
                "new_players_in_validation": (~val.player_id.isin(train.player_id)).mean(),
                "train_end": train.date.max().date(),
                "validation_start": val.date.min().date(),
            }
        )
    return pd.DataFrame(rows)
