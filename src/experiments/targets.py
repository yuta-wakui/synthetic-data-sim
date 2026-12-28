"""Target class schemes applied at experiment time.

original: target scores are used as class labels as they are.
grouped:  target scores are mapped to classes 1, 2, ... by the dataset's
          target_classes, e.g. [[1, 2], [3], [4, 5]] maps 1,2 -> 1, 3 -> 2,
          4,5 -> 3. Only for datasets that define target_classes.
"""

from typing import Any

import pandas as pd

from src.config import TARGET, score_range


SCHEMES = ("original", "grouped")


def schemes_for(config: dict[str, Any]) -> list[str]:
    """Target schemes run for a dataset."""

    return ["original", "grouped"] if "target_classes" in config else ["original"]


def class_mapping(config: dict[str, Any]) -> dict[int, int]:
    """Return {score: class} from target_classes, checking full coverage."""

    groups = config["target_classes"]
    mapping = {
        score: label
        for label, group in enumerate(groups, start=1)
        for score in group
    }

    scores = [score for group in groups for score in group]
    low, high = score_range(config, "target")

    if len(scores) != len(set(scores)):
        raise ValueError("target_classes: a score appears in more than one class.")

    if set(scores) != set(range(low, high + 1)):
        raise ValueError(
            f"target_classes must cover every score in [{low}, {high}] "
            f"exactly once, got {sorted(scores)}."
        )

    return mapping


def apply_scheme(
    df: pd.DataFrame,
    config: dict[str, Any],
    scheme: str,
) -> pd.DataFrame:
    """Return a copy of df with the target converted by the scheme."""

    if scheme not in SCHEMES:
        raise ValueError(f"Unknown target scheme: {scheme}. Available: {SCHEMES}")

    if scheme == "original":
        return df

    mapping = class_mapping(config)
    unknown = set(df[TARGET].unique()) - set(mapping)

    if unknown:
        raise ValueError(f"Target scores not in target_classes: {sorted(unknown)}")

    df = df.copy()
    df[TARGET] = df[TARGET].map(mapping).astype(int)
    return df
