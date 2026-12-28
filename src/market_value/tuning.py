"""Tune the models and test the feature groups in the season folds: ``python -m market_value.tuning``.

Search spaces were agreed after the baseline step (decision log, 2026-12-23). Gradient boosting runs
without early stopping: its internal validation split is random and would mix rows of the same
player across seasons. Every score comes from the season folds of the development set; the test
season is never touched here.

Writes to ``reports/``:

- ``tuned_params.json``: best parameters per model and the feature groups left out
- ``tuning_boosting.csv``, ``tuning_ridge.csv``: all search candidates with train and validation MAE
- ``ablation.csv``: change in validation MAE when one feature group is left out
"""

import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import loguniform, randint, uniform
from sklearn.model_selection import GridSearchCV, RandomizedSearchCV, cross_validate

from market_value.config import DATASET_PATH, PROJECT_ROOT, RANDOM_STATE
from market_value.preprocessing import FEATURE_GROUPS, TARGET, build_model, model_columns
from market_value.split import season_folds, split_test

REPORTS_DIR = PROJECT_ROOT / "reports"
PARAMS_PATH = REPORTS_DIR / "tuned_params.json"  # read by market_value.evaluate
N_CANDIDATES = 40
SCORING = "neg_mean_absolute_error"

BOOSTING_SPACE = {
    "model__learning_rate": loguniform(0.02, 0.2),
    "model__max_iter": randint(200, 1501),
    "model__max_leaf_nodes": randint(15, 128),
    "model__min_samples_leaf": randint(20, 201),
    "model__l2_regularization": uniform(0, 10),
    "model__max_features": uniform(0.5, 0.5),
    "model__loss": ["squared_error", "absolute_error"],
}
RIDGE_GRID = {"model__alpha": np.logspace(-2, 3, 11)}
# A group is left out only if dropping it lowers the mean validation MAE by more than this; smaller
# changes are within the noise of four folds.
MIN_GAIN = 0.001


def _plain(value):
    """JSON-friendly scalar."""
    return value.item() if hasattr(value, "item") else value


def search(model, space, X, y, folds, n_iter: int | None = None, scoring: str = SCORING):
    """Random search if ``n_iter`` is given, grid search otherwise; returns the fitted search."""
    common = {"scoring": scoring, "cv": folds, "return_train_score": True, "refit": False}
    if n_iter is None:
        searcher = GridSearchCV(model, space, **common)
    else:
        searcher = RandomizedSearchCV(model, space, n_iter=n_iter, random_state=RANDOM_STATE, **common)
    return searcher.fit(X, y)


def candidates_table(searcher, metric: str = "mae") -> pd.DataFrame:
    """One row per candidate: parameters, mean train and validation error, gap; best first.

    ``metric`` names the error behind the (negated) scores, such as ``mae`` or ``log_loss``.
    """
    results = pd.DataFrame(searcher.cv_results_)
    params = results["params"].apply(pd.Series).rename(columns=lambda c: c.removeprefix("model__"))
    table = params.assign(
        **{
            f"train_{metric}": -results["mean_train_score"],
            f"validation_{metric}": -results["mean_test_score"],
            "validation_sd": results["std_test_score"],
        }
    )
    table["gap"] = table[f"validation_{metric}"] - table[f"train_{metric}"]
    return table.sort_values(f"validation_{metric}").reset_index(drop=True)


def ablation(params: dict, X, y, folds) -> pd.DataFrame:
    """Validation MAE of the tuned boosting model with all groups and with each group left out."""
    rows = []
    for group, columns in {"none": [], **FEATURE_GROUPS}.items():
        model = build_model("boosting", drop=columns, **params)
        scores = -cross_validate(model, X, y, cv=folds, scoring=SCORING)["test_score"]
        rows.append({"left out": group, "columns": len(columns), "validation_mae": scores.mean(),
                     **{f"fold {i + 1}": s for i, s in enumerate(scores)}})  # fmt: skip
    table = pd.DataFrame(rows)
    table["change"] = table["validation_mae"] - table.loc[0, "validation_mae"]
    return table


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    parser.add_argument("--n-iter", type=int, default=N_CANDIDATES, help="boosting candidates")
    args = parser.parse_args()
    dev, _ = split_test(pd.read_parquet(args.data))
    X, y, folds = dev[model_columns()], dev[TARGET], season_folds(dev)
    REPORTS_DIR.mkdir(exist_ok=True)

    ridge = candidates_table(search(build_model("ridge"), RIDGE_GRID, X, y, folds))
    ridge.to_csv(REPORTS_DIR / "tuning_ridge.csv", index=False)
    print("ridge:\n", ridge.head(3).to_string(), flush=True)

    boosting = candidates_table(search(build_model("boosting"), BOOSTING_SPACE, X, y, folds, args.n_iter))
    boosting.to_csv(REPORTS_DIR / "tuning_boosting.csv", index=False)
    print("boosting:\n", boosting.head(5).to_string(), flush=True)

    best = {k: _plain(v) for k, v in boosting.iloc[0].items() if k not in
            ("train_mae", "validation_mae", "validation_sd", "gap")}  # fmt: skip
    groups = ablation(best, X, y, folds)
    groups.to_csv(REPORTS_DIR / "ablation.csv", index=False)
    print("ablation:\n", groups.to_string(), flush=True)

    dropped = groups.loc[groups["change"] < -MIN_GAIN, "left out"].tolist()
    tuned = {
        "boosting": {"params": best, "drop_groups": dropped},
        "ridge": {"params": {"alpha": _plain(ridge.loc[0, "alpha"])}, "drop_groups": []},
    }
    PARAMS_PATH.write_text(json.dumps(tuned, indent=2) + "\n")
    print(f"tuned parameters -> {PARAMS_PATH}")


if __name__ == "__main__":
    main()
