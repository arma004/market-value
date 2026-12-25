import json

import numpy as np
import pytest
from synthetic_rows import synthetic

from market_value.evaluate import candidates, tuned_model
from market_value.preprocessing import FEATURE_GROUPS, TARGET, build_model, model_columns
from market_value.tuning import ablation, candidates_table, search


def folds(n: int):
    """Two expanding folds over n rows in time order."""
    third = n // 3
    idx = np.arange(n)
    return [(idx[:third], idx[third : 2 * third]), (idx[: 2 * third], idx[2 * third :])]


def test_dropping_a_group_removes_its_columns():
    df = synthetic(300)
    model = build_model("boosting", drop=FEATURE_GROUPS["transfers"], max_iter=5)
    names = set(model.fit(df[model_columns()], df[TARGET])[:-1].get_feature_names_out())
    assert not names & set(FEATURE_GROUPS["transfers"])
    assert "age" in names


def test_unknown_columns_cannot_be_dropped():
    with pytest.raises(ValueError, match="unknown"):
        build_model("ridge", drop=["not_a_column"])


def test_search_table_reports_train_and_validation_error():
    df = synthetic(300)
    searcher = search(build_model("ridge"), {"model__alpha": [0.1, 10.0]}, df[model_columns()],
                      df[TARGET], folds(300))  # fmt: skip
    table = candidates_table(searcher)
    assert list(table["alpha"].sort_values()) == [0.1, 10.0]
    assert (table["validation_mae"] > 0).all() and (table["train_mae"] > 0).all()
    assert table["validation_mae"].is_monotonic_increasing
    assert np.allclose(table["gap"], table["validation_mae"] - table["train_mae"])


def test_ablation_has_one_row_per_group_and_the_full_model():
    df = synthetic(300)
    table = ablation({"max_iter": 5}, df[model_columns()], df[TARGET], folds(300))
    assert table["left out"].tolist() == ["none", *FEATURE_GROUPS]
    assert table.loc[0, "change"] == 0


def test_tuned_models_join_the_evaluation(tmp_path):
    path = tmp_path / "tuned_params.json"
    path.write_text(json.dumps({
        "boosting": {"params": {"max_iter": 5}, "drop_groups": ["awards"]},
        "ridge": {"params": {"alpha": 3.0}, "drop_groups": []},
    }))  # fmt: skip
    assert "gradient boosting (tuned)" in candidates(path)
    model = tuned_model("boosting", path)
    assert model.get_params()["model__max_iter"] == 5
    df = synthetic(200)
    names = set(model.fit(df[model_columns()], df[TARGET])[:-1].get_feature_names_out())
    assert not names & set(FEATURE_GROUPS["awards"])
    assert "gradient boosting (tuned)" not in candidates(tmp_path / "missing.json")
