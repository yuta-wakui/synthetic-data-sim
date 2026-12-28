"""Helpers for preprocessing: validation, cleaning, sampling and summary."""

from collections.abc import Iterable

import pandas as pd
from sklearn.model_selection import train_test_split

from src.config import TARGET, score_offset, valid_values


def select_columns(
    df: pd.DataFrame,
    target_column: str,
    feature_columns: list[str],
) -> pd.DataFrame:
    """Select the target and feature columns."""

    missing = [
        column for column in [target_column, *feature_columns]
        if column not in df.columns
    ]

    if missing:
        raise KeyError(f"Columns not found: {missing}")

    return df[[target_column, *feature_columns]].copy()


def validate_responses(
    df: pd.DataFrame,
    valid_values: Iterable[int],
) -> None:
    """Check that there are no missing or out-of-range responses."""

    # Validate missing values
    if df.isna().any().any():
        missing = df.columns[df.isna().any()].tolist()
        raise ValueError(f"Missing values detected in {missing}.")

    # Validate response values
    valid_values = set(valid_values)

    for column in df.columns:
        invalid = ~df[column].isin(valid_values)

        if invalid.any():
            raise ValueError(
                f"Invalid values detected in {column}: "
                f"{df.loc[invalid, column].unique()}"
            )


def to_scores(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Validate raw codes and convert them to scores.

    The target and features are validated and offset separately, and the
    target column is renamed to TARGET.
    """

    target_column = config["target_column"]
    feature_columns = config["feature_columns"]

    df = select_columns(df, target_column, feature_columns)
    validate_responses(df[[target_column]], valid_values(config, "target"))
    validate_responses(df[feature_columns], valid_values(config, "feature"))

    df = df.astype(int)
    df[target_column] += score_offset(config, "target")
    df[feature_columns] += score_offset(config, "feature")

    return df.rename(columns={target_column: TARGET})


def drop_invalid_rows(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Drop rows whose target or any feature is not a valid raw code.

    Missing values and codes such as "Do not know" are dropped here.
    """

    target_column = config["target_column"]
    feature_columns = config["feature_columns"]

    valid_target = df[target_column].isin(valid_values(config, "target"))
    valid_features = df[feature_columns].isin(
        valid_values(config, "feature")
    ).all(axis=1)

    print(f"Invalid or missing target: {(~valid_target).sum()}")
    print(f"Invalid or missing feature among valid targets: "
          f"{(valid_target & ~valid_features).sum()}")

    df = df[valid_target & valid_features]
    print(f"After dropping invalid rows: {len(df)}")

    return df


def stratified_sample(df: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Stratified random sample by target when sample_size is set.

    Used for large datasets that HAD cannot process as a whole.
    """

    sample_size = config.get("sample_size")

    if sample_size is None or sample_size >= len(df):
        return df

    sample, _ = train_test_split(
        df,
        train_size=sample_size,
        stratify=df[TARGET],
        random_state=config["sample_random_state"],
    )
    print(f"Stratified sample: {len(sample)} of {len(df)} rows")

    return sample.sort_index().reset_index(drop=True)


def summarize(df: pd.DataFrame) -> None:
    """Print the shape, target distribution and descriptive statistics."""

    print(f"\nProcessed data shape: {df.shape}")
    print(f"Number of features: {df.shape[1] - 1}")

    print("\nTarget distribution:")
    print(df[TARGET].value_counts().sort_index())

    print("\nDescriptive statistics:")
    print(df.describe().T)


def drop_duplicate_rows(df: pd.DataFrame) -> pd.DataFrame:
    """Drop records identical in every column (IDs included)."""

    n_duplicates = df.duplicated().sum()
    df = df.drop_duplicates()
    print(f"Duplicates dropped: {n_duplicates}, remaining: {len(df)}")

    return df
