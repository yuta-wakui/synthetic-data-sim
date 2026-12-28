import pandas as pd
import pytest

from src.synthetic.import_had import discretize, discretize_scores


def test_discretize_clips_and_rounds_half_up():
    values = pd.DataFrame(
        {"x": [-2.7, 0.49, 0.5, 1.5, 2.5, 3.49, 4.5, 5.0, 5.6, 8.3]}
    )

    result = discretize(values, low=1, high=5)

    assert result["x"].tolist() == [1, 1, 1, 2, 3, 3, 5, 5, 5, 5]
    assert result["x"].dtype.kind == "i"


def test_discretize_zero_based_range():
    values = pd.DataFrame({"x": [-4.2, -0.4, 0.5, 9.5, 10.4, 14.8]})

    result = discretize(values, low=0, high=10)

    assert result["x"].tolist() == [0, 0, 1, 10, 10, 10]


def test_discretize_scores_uses_separate_target_and_feature_ranges():
    config = {
        "target_valid_range": [1, 4],
        "target_score_offset": 0,
        "feature_valid_range": [1, 7],
        "feature_score_offset": -1,
    }
    values = pd.DataFrame(
        {"target": [0.2, 2.5, 4.6, 6.0], "Q1": [-1.0, 2.5, 4.6, 6.7]}
    )

    result = discretize_scores(values, config)

    # target: [1, 4], features: [0, 6]
    assert result["target"].tolist() == [1, 3, 4, 4]
    assert result["Q1"].tolist() == [0, 3, 5, 6]



def test_select_data_columns_drops_blank_header_extras():
    from src.synthetic.import_had import select_data_columns

    df = pd.DataFrame({
        "ID": [1, 2],
        "v1": [1.5, 2.5],
        "Unnamed: 2": [None, None],
        "Unnamed: 3": ["分析コード:", None],   # HAD note next to the data
    })

    assert list(select_data_columns(df, ["ID", "v1"], "x").columns) == ["ID", "v1"]


def test_select_data_columns_rejects_input_sheet():
    from src.synthetic.import_had import InvalidOutput, select_data_columns

    df = pd.DataFrame({"変数名": [None], "ID": [1], "target": [3]})

    with pytest.raises(InvalidOutput):
        select_data_columns(df, ["ID", "v1"], "x")


def test_check_moments_detects_other_source():
    import numpy as np

    from src.synthetic.import_had import check_moments

    rng = np.random.default_rng(0)
    source = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))
    other = pd.DataFrame(rng.normal(size=(200, 3)), columns=list("abc"))

    assert check_moments(source, source) < 1e-12
    assert check_moments(other, source) > 1e-2
