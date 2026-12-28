"""Preprocessing pipelines for the market value models (decision log, 2026-12-23).

Missing values are treated by their cause:

- **structural** (nothing to measure): filled with their meaning before any fitting, because the
  fill does not depend on the data. No paid transfer means a fee of 0, never moved or never on an
  award list means ``NEVER_YEARS`` years since; ``has_paid_fee`` and ``has_moved`` keep the
  difference visible.
- **calendar** (the source did not exist yet): left as NaN for gradient boosting, which handles it
  natively; imputed with the training median plus an indicator for Ridge.
- **profile** (gaps in the player profile): imputed without an indicator, because profile gaps are
  slightly more common for players who stopped earlier.

``DriftAdjustedRegressor`` can take market drift out of the target (the model learns
``log10(value) - log10(market_index_m)`` and adds the index back). It is off by default: in the
season folds it did worse than the plain target, because the money features already follow the
market and the offset counts the drift twice.
Everything that learns from data sits inside the returned pipeline, so it is fitted on the training
rows of each fold only.
"""

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, RegressorMixin, clone
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.pipeline import FunctionTransformer, Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

from market_value.config import RANDOM_STATE
from market_value.sources.awards import AWARDS

TARGET = "log_value"
INDEX_COLUMN = "market_index_m"
# Longer than any gap observed in the data (18.8 years), so "never" stays apart from "long ago".
NEVER_YEARS = 30.0
# Categories rarer than this share of the training rows are pooled into one "infrequent" level.
MIN_CATEGORY_SHARE = 0.002

CATEGORICAL = ["league", "position", "sub_position", "foot", "country_of_citizenship"]
PROFILE_NUMERIC = ["age", "height_in_cm", "eu_citizen"]
AWARD_YEARS = [f"{award}_years_since" for award in AWARDS]
AWARD_SCORES = [f"{award}_{kind}" for award in AWARDS for kind in ("points", "count")]
NUMERIC = [
    # playing time and output
    "squad_games", "starts", "minutes", "league_minutes", "europe_minutes", "champions_league_minutes",
    "cup_minutes", "subbed_on", "subbed_off", "prev_minutes", "prev_league_minutes", "minutes_trend",
    "n_clubs", "goals", "assists", "europe_goal_contributions", "prev_goal_contributions",
    "yellow_cards", "red_cards",
    # absences
    "club_league_games", "availability", "longest_absence", "current_absence", "missed_last_90_days",
    # club and league
    "club_ppg", "club_league_position", "club_elo", "opponent_elo", "league_elo", "club_revenue_rank",
    "league_top_revenue_m",
    # transfers, with the indicators added by ``fill_structural``
    "n_transfers", "years_since_transfer", "last_paid_fee", "max_paid_fee", "has_paid_fee", "has_moved",
    # popularity and awards
    "page_views_12m", "page_views_3m", *AWARD_SCORES, *AWARD_YEARS,
]  # fmt: skip
# Long-tailed, non-negative features that Ridge sees as log10(1 + x) (raw skew above 1 in notebook 02).
LOG_FEATURES = [
    "europe_minutes", "champions_league_minutes", "cup_minutes", "subbed_on", "subbed_off", "n_clubs",
    "goals", "assists", "europe_goal_contributions", "prev_goal_contributions", "yellow_cards",
    "red_cards", "longest_absence", "current_absence", "missed_last_90_days", "league_top_revenue_m",
    "n_transfers", "years_since_transfer", "last_paid_fee", "max_paid_fee", "page_views_12m",
    "page_views_3m", *AWARD_SCORES,
]  # fmt: skip
# Groups for the feature-group ablation; together they cover every column the model sees.
FEATURE_GROUPS = {
    "profile": ["age", "height_in_cm", "eu_citizen", "foot", "country_of_citizenship"],
    "position": ["position", "sub_position"],
    "playing time": [
        "squad_games", "starts", "minutes", "league_minutes", "europe_minutes", "champions_league_minutes",
        "cup_minutes", "subbed_on", "subbed_off", "prev_minutes", "prev_league_minutes", "minutes_trend",
        "n_clubs",
    ],
    "output": [
        "goals", "assists", "europe_goal_contributions", "prev_goal_contributions", "yellow_cards",
        "red_cards",
    ],
    "absences": ["club_league_games", "availability", "longest_absence", "current_absence",
                 "missed_last_90_days"],
    "club and league": ["league", "club_ppg", "club_league_position", "club_elo", "opponent_elo",
                        "league_elo", "club_revenue_rank", "league_top_revenue_m"],
    "transfers": ["n_transfers", "years_since_transfer", "last_paid_fee", "max_paid_fee", "has_paid_fee",
                  "has_moved"],
    "awards": [*AWARD_SCORES, *AWARD_YEARS],
    "popularity": ["page_views_12m", "page_views_3m"],
}  # fmt: skip
INPUT_COLUMNS = CATEGORICAL + PROFILE_NUMERIC + [c for c in NUMERIC if not c.startswith("has_")]
# In the dataset but not a model input: identifiers, dates, target, duplicates and the index.
NOT_FEATURES = [
    "player_id", "date", "value", "log_value", "season", "club_id", "league_name", "first_event_date",
    "last_event_date", INDEX_COLUMN,
    # 73 % missing and ρ = -0.93 with club_revenue_rank, which already codes "outside the top 30"
    "club_revenue_m",
]  # fmt: skip


def fill_structural(X: pd.DataFrame) -> pd.DataFrame:
    """Fill the gaps that mean "none" with their value and add ``has_paid_fee`` and ``has_moved``.

    Stateless: the fills follow from the meaning of the gap, not from the data.
    """
    X = X.copy()
    X["has_paid_fee"] = X["last_paid_fee"].notna().astype("float64")
    X["has_moved"] = X["years_since_transfer"].notna().astype("float64")
    X[["last_paid_fee", "max_paid_fee"]] = X[["last_paid_fee", "max_paid_fee"]].fillna(0.0)
    years = ["years_since_transfer", *AWARD_YEARS]
    X[years] = X[years].fillna(NEVER_YEARS)
    numeric = PROFILE_NUMERIC + NUMERIC
    X[numeric] = X[numeric].astype("float64")
    return X


def _structural_names(transformer, names):
    return [*names, "has_paid_fee", "has_moved"]


def _log10_1p(x):
    return np.log10(1.0 + x)


def _encoder() -> Pipeline:
    return make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(
            handle_unknown="infrequent_if_exist", min_frequency=MIN_CATEGORY_SHARE, sparse_output=False
        ),
    )


def _keep(columns: list[str], drop: frozenset[str]) -> list[str]:
    return [c for c in columns if c not in drop]


def _tree_columns(drop: frozenset[str], extra: tuple[str, ...] = ()) -> ColumnTransformer:
    parts = [
        ("categorical", _encoder(), _keep(CATEGORICAL, drop)),
        ("profile", SimpleImputer(strategy="median"), _keep(PROFILE_NUMERIC, drop)),
        ("numeric", "passthrough", _keep(NUMERIC, drop)),
    ]
    if extra:
        parts.append(("extra", "passthrough", list(extra)))
    return ColumnTransformer(parts, verbose_feature_names_out=False)


def _linear_columns(drop: frozenset[str], extra: tuple[str, ...] = ()) -> ColumnTransformer:
    plain = _keep([c for c in NUMERIC if c not in LOG_FEATURES], drop) + list(extra)
    profile = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    return ColumnTransformer(
        [
            ("categorical", _encoder(), _keep(CATEGORICAL, drop)),
            ("profile", profile, _keep(PROFILE_NUMERIC, drop)),
            (
                "log",
                make_pipeline(
                    FunctionTransformer(_log10_1p, feature_names_out="one-to-one"),
                    SimpleImputer(strategy="median", add_indicator=True),
                    StandardScaler(),
                ),
                _keep(LOG_FEATURES, drop),
            ),
            (
                "numeric",
                make_pipeline(SimpleImputer(strategy="median", add_indicator=True), StandardScaler()),
                plain,
            ),
        ],
        verbose_feature_names_out=False,
    )


class DriftAdjustedRegressor(RegressorMixin, BaseEstimator):
    """Fit ``regressor`` on the target minus ``log10`` of a market index and add it back on predict.

    Parameters
    ----------
    regressor : estimator
        Regressor or pipeline that predicts the adjusted target; it should ignore ``index_column``.
    index_column : str
        Column of ``X`` with the market index known at each row's date (positive).
    """

    def __init__(self, regressor, index_column: str = INDEX_COLUMN) -> None:
        self.regressor = regressor
        self.index_column = index_column

    def _offset(self, X: pd.DataFrame) -> np.ndarray:
        index = X[self.index_column].to_numpy(dtype="float64")
        if np.isnan(index).any() or (index <= 0).any():
            raise ValueError(f"{self.index_column} must be known and positive for every row")
        return np.log10(index)

    def fit(self, X: pd.DataFrame, y) -> "DriftAdjustedRegressor":
        self.regressor_ = clone(self.regressor).fit(X, np.asarray(y, dtype="float64") - self._offset(X))
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.regressor_.predict(X) + self._offset(X)


def build_model(kind: str = "boosting", adjust_drift: bool = False, drop=(), extra=(), **params):
    """Return an unfitted pipeline from raw dataset columns to ``log10(value)``.

    Parameters
    ----------
    kind : {"boosting", "ridge", "boosting_classifier"}
        ``boosting``: HistGradientBoostingRegressor, calendar gaps stay NaN.
        ``boosting_classifier``: HistGradientBoostingClassifier on the same columns.
        ``ridge``: Ridge on scaled features, long tails log-transformed, gaps imputed with indicators.
    adjust_drift : bool
        Wrap the pipeline in ``DriftAdjustedRegressor`` (target relative to the market index).
    drop : iterable of str
        Columns the model leaves out (after the structural fill, so ``has_paid_fee`` and
        ``has_moved`` can be dropped too); used for the feature-group ablation.
    extra : iterable of str
        Further numeric columns of ``X`` used as they are (trees) or imputed and scaled (Ridge),
        such as the current value in the forecast of the next update.
    **params
        Passed to the regressor.

    Returns
    -------
    sklearn estimator
        Takes ``X = df[model_columns()]`` and ``y = df[TARGET]``.
    """
    drop, extra = frozenset(drop), tuple(extra)
    unknown = drop - set(INPUT_COLUMNS) - {"has_paid_fee", "has_moved"}
    if unknown:
        raise ValueError(f"cannot drop unknown columns {sorted(unknown)}")
    if kind == "boosting":
        columns = _tree_columns(drop, extra)
        regressor = HistGradientBoostingRegressor(**{"random_state": RANDOM_STATE, **params})
    elif kind == "boosting_classifier":
        columns = _tree_columns(drop, extra)
        regressor = HistGradientBoostingClassifier(**{"random_state": RANDOM_STATE, **params})
    elif kind == "ridge":
        columns = _linear_columns(drop, extra)
        regressor = Ridge(**params)
    else:
        raise ValueError(f"unknown model kind {kind!r}")
    pipeline = Pipeline(
        [
            ("structural", FunctionTransformer(fill_structural, feature_names_out=_structural_names)),
            ("columns", columns),
            ("model", regressor),
        ]
    ).set_output(transform="pandas")
    return DriftAdjustedRegressor(pipeline) if adjust_drift else pipeline


def model_columns() -> list[str]:
    """Dataset columns the models take as ``X``: the inputs plus the market index."""
    return INPUT_COLUMNS + [INDEX_COLUMN]
