"""Explain both models and find where they fail: ``python -m market_value.interpret``.

What the models rely on is measured on the last validation season, with models fitted on the
seasons before it, so the test season adds nothing to the reasoning about features:

- permutation importance per feature group: the columns of one group are shuffled together and
  the loss rises by as much as the model relies on them (MAE for the market value model, log loss
  for the forecast's direction classifier). Shuffling a group keeps correlated columns inside it
  together, so the effect is not split between twins.
- partial dependence: the average prediction when one feature is set to the same value for every
  row, at the 5th to 95th percentile of that feature.

Where the market value model fails is read from the test season, with the model frozen in
``market_value.final_test``; this is reporting only, nothing is changed on it.

Writes ``reports/interpretation.md`` and ``reports/interpretation_importance.csv``.
"""

import argparse
from collections.abc import Callable

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import log_loss

from market_value.baseline import age_band
from market_value.config import DATASET_PATH
from market_value.evaluate import REPORTS_DIR, markdown, mdape, tuned_model
from market_value.forecast import (
    CURRENT,
    FORECAST_TARGET,
    GAP,
    VALUE_BANDS,
    direction,
    forecast_columns,
    load_pairs,
    split_forecast_test,
    target_folds,
    tuned_forecasts,
)
from market_value.preprocessing import FEATURE_GROUPS, TARGET, model_columns
from market_value.split import season_folds, split_test

PD_QUANTILES = (0.05, 0.25, 0.5, 0.75, 0.95)
MARKET_VALUE_FEATURES = ("age", "minutes", "club_elo", "page_views_12m", "max_paid_fee")
FORECAST_FEATURES = (GAP, "age", "last_change", "days_since_update")
FORECAST_GROUPS = {**FEATURE_GROUPS, "current value and last update": CURRENT, "model gap": [GAP]}
VALUE_LABELS = ["under €1m", "€1-5m", "€5-20m", "€20m+"]


def group_importance(
    model,
    X: pd.DataFrame,
    y,
    groups: dict[str, list[str]],
    loss: Callable,
    n_repeats: int = 5,
    seed: int = 0,
) -> pd.DataFrame:
    """Rise of ``loss(model, X, y)`` when the columns of one group are shuffled together.

    Parameters
    ----------
    model : fitted estimator
    X : pandas.DataFrame
        Rows to score; columns of a group missing from ``X`` are ignored.
    groups : dict
        Column lists by group name.
    loss : callable
        ``loss(model, X, y) -> float``, lower is better.

    Returns
    -------
    pandas.DataFrame
        Mean and standard deviation of the rise per group, largest first.
    """
    rng = np.random.default_rng(seed)
    base = loss(model, X, y)
    rows = []
    for name, columns in groups.items():
        columns = [c for c in columns if c in X.columns]
        rises = []
        for _ in range(n_repeats):
            shuffled = X.copy()
            shuffled[columns] = X[columns].iloc[rng.permutation(len(X))].set_axis(X.index)
            rises.append(loss(model, shuffled, y) - base)
        rows.append({"group": name, "rise": float(np.mean(rises)), "sd": float(np.std(rises))})
    return pd.DataFrame(rows).set_index("group").sort_values("rise", ascending=False)


def partial_dependence(
    predict: Callable, X: pd.DataFrame, feature: str, quantiles=PD_QUANTILES
) -> pd.DataFrame:
    """Mean of ``predict(X)`` with ``feature`` set to each quantile of its observed values."""
    grid = X[feature].dropna().quantile(list(quantiles)).drop_duplicates()
    rows = []
    for q, value in grid.items():
        fixed = X.copy()
        fixed[feature] = value
        prediction = float(np.mean(predict(fixed)))
        rows.append({"quantile": f"{q:.0%}", "value": float(value), "prediction": prediction})
    return pd.DataFrame(rows).set_index("quantile")


def _mae(model, X, y) -> float:
    return float(np.mean(np.abs(model.predict(X) - np.asarray(y))))


def _log_loss(model, X, y) -> float:
    return float(log_loss(y, model.predict_proba(X), labels=model.classes_))


def segment_errors(y_true_log, y_pred_log, segments: pd.Series) -> pd.DataFrame:
    """Rows, MAE, bias and MdAPE of the log10 value per segment."""
    frame = pd.DataFrame({"true": np.asarray(y_true_log), "pred": np.asarray(y_pred_log)})
    frame["segment"] = np.asarray(segments)
    rows = []
    for segment, part in frame.groupby("segment", sort=False):
        rows.append({
            "segment": segment,
            "rows": len(part),
            "mae": float(np.mean(np.abs(part["pred"] - part["true"]))),
            "bias": float(np.mean(part["pred"] - part["true"])),
            "mdape": mdape(part["true"].to_numpy(), part["pred"].to_numpy()),
        })  # fmt: skip
    return pd.DataFrame(rows).set_index("segment").sort_index(key=_natural_order)


def _natural_order(index: pd.Index) -> pd.Index:
    """Value and age bands in their own order, other segments alphabetically."""
    order = [*VALUE_LABELS, "<=20", "21-23", "24-26", "27-29", "30-32", "33+", "unknown"]
    return pd.Index([f"{order.index(v):02d}" if v in order else f"zz{v}" for v in index])


def value_band(value: pd.Series) -> pd.Series:
    return pd.cut(value, VALUE_BANDS, labels=VALUE_LABELS, right=False).astype("object")


def market_value_section(dev: pd.DataFrame, test: pd.DataFrame, sample: int) -> tuple[str, pd.DataFrame]:
    """Importance and partial dependence on the last validation season, errors per test segment."""
    train, valid = season_folds(dev)[-1]
    X, y = dev[model_columns()], dev[TARGET]
    model = clone(tuned_model("boosting")).fit(X.iloc[train], y.iloc[train])
    X_valid = X.iloc[valid]
    importance = group_importance(model, X_valid, y.iloc[valid], FEATURE_GROUPS, _mae)
    season = int(dev["season"].iloc[valid[0]])
    text = (
        "## Market value model\n\n"
        f"### What it relies on\n\nTuned gradient boosting fitted on the seasons before {season}/"
        f"{(season + 1) % 100:02d} and scored on that season. `rise`: increase of the log10 MAE when the "
        "group is shuffled (mean of five shuffles).\n\n" + markdown(importance)
    )
    rows = X_valid.sample(min(sample, len(X_valid)), random_state=0)
    for feature in MARKET_VALUE_FEATURES:
        table = partial_dependence(model.predict, rows, feature)
        table["prediction"] = 10 ** table["prediction"] / 1e6
        text += f"\n\n### Partial dependence: `{feature}`\n\nPrediction in € million (geometric mean).\n\n"
        text += markdown(table.rename(columns={"prediction": "value €m"}))
    final = clone(tuned_model("boosting")).fit(X, y)
    prediction = final.predict(test[model_columns()])
    segments = {
        "league": test["league_name"],
        "position": test["position"].fillna("unknown"),
        "value band (Transfermarkt)": value_band(test["value"]),
        "age band": age_band(test["age"]),
        "known player": test["player_id"].isin(dev["player_id"]).map({True: "known", False: "new"}),
    }
    text += (
        "\n\n### Where it fails\n\nTest season 2025/26, model fitted on every development season "
        "(as in the final test). Reporting only: nothing was changed on these results.\n"
    )
    for name, segment in segments.items():
        text += f"\n#### Per {name}\n\n" + markdown(segment_errors(test[TARGET], prediction, segment)) + "\n"
    return text, importance.assign(model="market value")


def forecast_section(pairs: pd.DataFrame, sample: int) -> tuple[str, pd.DataFrame]:
    """Importance and partial dependence of the direction classifier on the last target fold."""
    dev, _ = split_forecast_test(pairs)
    train, valid = target_folds(dev)[-1]
    X, moves = dev[forecast_columns()], direction(dev[FORECAST_TARGET])
    classifier = clone(tuned_forecasts()["two-part boosting (tuned)"].classifier)
    classifier.fit(X.iloc[train], moves[train])
    X_valid = X.iloc[valid]
    importance = group_importance(classifier, X_valid, moves[valid], FORECAST_GROUPS, _log_loss)
    season = int(dev["target_season"].iloc[valid[0]])
    down = list(classifier.classes_).index(-1)
    text = (
        "## Next-update forecast\n\n"
        "### What the direction classifier relies on\n\nFitted on the pairs with a next valuation "
        f"before {season}/{(season + 1) % 100:02d} (2019/20 left out) and scored on that season. `rise`: "
        "increase of the log loss when the group is shuffled.\n\n" + markdown(importance)
    )
    rows = X_valid.sample(min(sample, len(X_valid)), random_state=0)
    for feature in FORECAST_FEATURES:
        table = partial_dependence(lambda frame: classifier.predict_proba(frame)[:, down], rows, feature)
        text += f"\n\n### Partial dependence: `{feature}`\n\nMean chance of a downgrade.\n\n"
        text += markdown(table.rename(columns={"prediction": "chance of downgrade"}))
    return text + "\n", importance.assign(model="forecast direction")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    parser.add_argument("--sample", type=int, default=3000, help="rows per partial dependence curve")
    args = parser.parse_args()
    dev, test = split_test(pd.read_parquet(args.data))
    market_text, market_importance = market_value_section(dev, test, args.sample)
    forecast_text, forecast_importance = forecast_section(load_pairs(args.data), args.sample)
    REPORTS_DIR.mkdir(exist_ok=True)
    pd.concat([market_importance, forecast_importance]).to_csv(REPORTS_DIR / "interpretation_importance.csv")
    text = "# Interpretation\n\n" + market_text + "\n" + forecast_text
    (REPORTS_DIR / "interpretation.md").write_text(text)
    print(text)


if __name__ == "__main__":
    main()
