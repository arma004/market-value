"""Tune the next-update forecast in the target folds: ``python -m market_value.forecast_tuning``.

Searches, all on the development pairs (next valuation before the test season):

- the direction classifier of the two-part model, scored by log loss
- the size models for downgrades and for upgrades, each fitted and scored on those pairs only
- the single gradient boosting regressor, the reference for the expected change

The spaces are the market value model's (``market_value.tuning``); the classifier grows three trees
per round, so it gets fewer rounds. Each search writes ``reports/forecast_tuning_<part>.csv`` and
updates ``reports/forecast_params.json`` as soon as it finishes.
"""

import argparse
import json

import numpy as np
from scipy.stats import loguniform, randint, uniform

from market_value.config import DATASET_PATH
from market_value.evaluate import REPORTS_DIR
from market_value.forecast import (
    CURRENT,
    FORECAST_PARAMS_PATH,
    FORECAST_TARGET,
    GAP,
    direction,
    forecast_columns,
    load_pairs,
    split_forecast_test,
    target_folds,
)
from market_value.preprocessing import build_model
from market_value.tuning import BOOSTING_SPACE, _plain, candidates_table, search

EXTRA = [*CURRENT, GAP]
CLASSIFIER_SPACE = {
    "model__learning_rate": loguniform(0.02, 0.2),
    "model__max_iter": randint(100, 801),
    "model__max_leaf_nodes": randint(15, 128),
    "model__min_samples_leaf": randint(20, 401),
    "model__l2_regularization": uniform(0, 10),
    "model__max_features": uniform(0.5, 0.5),
}
N_CANDIDATES = {"classifier": 30, "down": 20, "up": 20, "regressor": 20}
SUMMARY = ("train_", "validation_", "gap")


def subset_folds(folds, mask: np.ndarray):
    """The folds restricted to the rows in ``mask``, as positions into the subset."""
    position = np.cumsum(mask) - 1
    return [(position[train[mask[train]]], position[valid[mask[valid]]]) for train, valid in folds]


INTEGER_PARAMS = ("max_iter", "max_leaf_nodes", "min_samples_leaf")


def best_params(table) -> dict:
    """Parameters of the best candidate; counts can come back as floats and are cast to int."""
    best = table.iloc[0]
    keep = [k for k in best.index if not k.startswith(SUMMARY) and k != "validation_sd"]
    return {k: int(best[k]) if k in INTEGER_PARAMS else _plain(best[k]) for k in keep}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", default=DATASET_PATH, help="dataset built by market_value.data")
    parser.add_argument("--only", nargs="*", choices=list(N_CANDIDATES), help="run only these searches")
    args = parser.parse_args()
    dev, _ = split_forecast_test(load_pairs(args.data))  # test-season targets stay out
    X, y, folds = dev[forecast_columns()], dev[FORECAST_TARGET].to_numpy(), target_folds(dev)
    moves = direction(y)
    chosen = json.loads(FORECAST_PARAMS_PATH.read_text()) if FORECAST_PARAMS_PATH.exists() else {}
    REPORTS_DIR.mkdir(exist_ok=True)
    for part in args.only or list(N_CANDIDATES):
        if part == "classifier":
            model, space, scoring, metric = (
                build_model("boosting_classifier", extra=EXTRA),
                CLASSIFIER_SPACE,
                "neg_log_loss",
                "log_loss",
            )
            target, part_folds, rows = moves, folds, slice(None)
        else:
            model, space, scoring, metric = (
                build_model("boosting", extra=EXTRA),
                BOOSTING_SPACE,
                "neg_mean_absolute_error",
                "mae",
            )
            mask = {"down": moves == -1, "up": moves == 1, "regressor": np.ones(len(y), bool)}[part]
            target, part_folds, rows = y[mask], subset_folds(folds, mask), mask
        table = candidates_table(
            search(
                model,
                space,
                X[rows] if part != "classifier" else X,
                target,
                part_folds,
                N_CANDIDATES[part],
                scoring,
            ),
            metric,
        )
        table.to_csv(REPORTS_DIR / f"forecast_tuning_{part}.csv", index=False)
        print(f"{part}:\n", table.head(3).to_string(), flush=True)
        chosen[part] = best_params(table)
        FORECAST_PARAMS_PATH.write_text(json.dumps(chosen, indent=2) + "\n")
    print(f"tuned parameters -> {FORECAST_PARAMS_PATH}")


if __name__ == "__main__":
    main()
