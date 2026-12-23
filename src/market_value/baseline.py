"""Lookup baseline: median log10 value per league × position × age band of the training rows.

This is the simplest credible way to price a player without a model, and every model has to beat
it. Cells without training rows fall back to coarser groups and finally to the overall median.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin

# Upper bounds of the age bands (inclusive); older players fall into the last band.
AGE_BANDS = (20, 23, 26, 29, 32)
GROUPS = ("league", "position", "age_band")


def age_band(age: pd.Series) -> pd.Series:
    """Band label per age: ``"<=20"``, ``"21-23"``, ..., ``"33+"``; missing ages get ``"unknown"``."""
    edges = [-np.inf, *AGE_BANDS, np.inf]
    labels = [f"<={AGE_BANDS[0]}"]
    labels += [f"{lo + 1}-{hi}" for lo, hi in zip(AGE_BANDS[:-1], AGE_BANDS[1:], strict=True)]
    labels += [f"{AGE_BANDS[-1] + 1}+"]
    bands = pd.cut(np.floor(age), edges, labels=labels, right=True).astype("object")
    return bands.where(age.notna(), "unknown")


class GroupMedianRegressor(RegressorMixin, BaseEstimator):
    """Predict the median target of the training rows in the same league, position and age band.

    Parameters
    ----------
    groups : tuple of str
        Grouping columns, finest last. A cell without training rows falls back to the groups
        without the last column, and so on, down to the overall median.
    """

    def __init__(self, groups: tuple[str, ...] = GROUPS) -> None:
        self.groups = groups

    @staticmethod
    def _keys(X: pd.DataFrame) -> pd.DataFrame:
        keys = X[["league", "position"]].astype("object").fillna("unknown")
        return keys.assign(age_band=age_band(X["age"]))

    def fit(self, X: pd.DataFrame, y) -> "GroupMedianRegressor":
        keys = self._keys(X)
        y = pd.Series(np.asarray(y, dtype="float64"), index=keys.index)
        self.levels_ = [
            y.groupby([keys[c] for c in self.groups[:k]]).median() for k in range(len(self.groups), 0, -1)
        ]
        self.overall_ = float(y.median())
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        keys = self._keys(X)
        prediction = pd.Series(np.nan, index=keys.index)
        for level in self.levels_:
            columns = list(level.index.names)
            lookup = pd.MultiIndex.from_frame(keys[columns]) if len(columns) > 1 else keys[columns[0]]
            found = pd.Series(level.reindex(lookup).to_numpy(), index=keys.index)
            prediction = prediction.fillna(found)
        return prediction.fillna(self.overall_).to_numpy()
