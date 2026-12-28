import pandas as pd
import pytest

from src.experiments.compare import compare_conditions


def test_compare_conditions():
    a = pd.Series({"LR": 0.50, "RF": 0.60, "NB": 0.40})
    b = pd.Series({"NB": 0.30, "LR": 0.45, "RF": 0.58})  # different order

    result = compare_conditions(a, b)

    assert result["n_models"] == 3
    assert result["spearman"] == pytest.approx(1.0)
    assert result["mae"] == pytest.approx((0.05 + 0.02 + 0.10) / 3)
    assert result["mean_diff"] == pytest.approx(-(0.05 + 0.02 + 0.10) / 3)
    assert result["best_model_A"] == "RF"
    assert result["best_model_B"] == "RF"
