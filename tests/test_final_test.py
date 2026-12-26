import json
import sys

import numpy as np
import pandas as pd
import pytest
from synthetic_rows import synthetic

from market_value import final_test
from market_value.final_test import CHOSEN, frozen_models, report, score_test_season
from market_value.preprocessing import TARGET


@pytest.fixture
def params(tmp_path):
    path = tmp_path / "tuned_params.json"
    path.write_text(json.dumps({
        "boosting": {"params": {"max_iter": 5}, "drop_groups": []},
        "ridge": {"params": {"alpha": 3.0}, "drop_groups": []},
    }))  # fmt: skip
    return path


def split_rows():
    """Development rows before July 2025 and test rows after; half the test players are known."""
    dev, test = synthetic(300, seed=1), synthetic(120, seed=2)
    dev["player_id"] = np.arange(300)
    test["player_id"] = np.r_[np.arange(60), np.arange(1000, 1060)]
    dev["date"] = pd.date_range("2015-07-01", periods=300, freq="10D")
    test["date"] = pd.date_range("2025-07-01", periods=120, freq="3D")
    return dev, test


def test_models_are_fitted_on_the_development_rows_only(params):
    dev, test = split_rows()
    scores, fitted, _ = score_test_season(frozen_models(params), dev, test)
    assert list(scores.index) == ["overall median", "lookup baseline", "ridge (tuned)", CHOSEN]
    assert np.isclose(fitted["overall median"].constant_[0][0], dev[TARGET].median())
    assert (scores["rows"] == len(test)).all()


def test_known_and_new_players_are_scored_separately(params):
    dev, test = split_rows()
    scores, fitted, _ = score_test_season(
        {"overall median": frozen_models(params)["overall median"]}, dev, test
    )
    error = np.abs(dev[TARGET].median() - test[TARGET])
    assert np.isclose(scores.loc["overall median", "mae_known"], error[:60].mean())
    assert np.isclose(scores.loc["overall median", "mae_new"], error[60:].mean())


def test_bias_is_reported_per_quarter_of_the_test_period(params):
    dev, test = split_rows()
    _, _, bias = score_test_season(frozen_models(params), dev, test)
    assert list(bias.columns) == ["2025Q3", "2025Q4", "2026Q1", "2026Q2"]
    scores, _, bias = score_test_season(frozen_models(params), dev, test)
    text = report(scores, bias, validation=None, test=test)
    assert "Bias per quarter" in text and "2025Q3" in text


def test_a_second_run_is_refused(tmp_path, monkeypatch):
    done = tmp_path / "test_results.csv"
    done.write_text("model\n")
    monkeypatch.setattr(final_test, "RESULTS_PATH", done)
    monkeypatch.setattr(sys, "argv", ["final_test"])
    with pytest.raises(SystemExit, match="--rerun"):
        final_test.main()
