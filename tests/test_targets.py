import pandas as pd
import pytest

from src.experiments.targets import apply_scheme, class_mapping, schemes_for


CONFIG = {
    "target_valid_range": [1, 11],
    "target_score_offset": -1,
    "target_classes": [[0, 1], [2, 3], [4, 5, 6], [7, 8], [9, 10]],
}


def test_grouped_scheme_maps_scores_to_classes():
    df = pd.DataFrame({"target": list(range(11)), "Q1": [0] * 11})

    result = apply_scheme(df, CONFIG, "grouped")

    assert result["target"].tolist() == [1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5]
    assert df["target"].tolist() == list(range(11))  # input unchanged


def test_original_scheme_keeps_scores():
    df = pd.DataFrame({"target": [0, 5, 10]})

    assert apply_scheme(df, CONFIG, "original")["target"].tolist() == [0, 5, 10]


@pytest.mark.parametrize(
    "classes",
    [
        [[0, 1], [2, 3], [4, 5, 6], [7, 8], [9]],        # 10 missing
        [[0, 1], [1, 2, 3], [4, 5, 6], [7, 8], [9, 10]],  # 1 duplicated
    ],
)
def test_class_mapping_requires_exact_coverage(classes):
    with pytest.raises(ValueError):
        class_mapping({**CONFIG, "target_classes": classes})


def test_grouped_scheme_only_with_target_classes():
    assert schemes_for({"target_classes": [[0], [1]]}) == ["original", "grouped"]
    assert schemes_for({}) == ["original"]
