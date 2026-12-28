"""Preprocess raw datasets, as described by each dataset's configuration.

    python -m src.preprocessing.preprocess --config FILE [--dataset NAME ...]

Steps for each dataset:

1. Read raw_file (under paths.raw; a glob pattern that must match one file).
   - .xlsx/.xlsm/.xls: read sheet_name (default: first sheet) with the
     column names in row header_row (0-based, default 0).
   - other files: comma-separated text with a header line. If
     unquoted_comma_column is set, values of that column may contain
     unquoted commas (thousands separators, e.g. 1,438); they are removed.
   With one_dataset_per_file: true, each file matching raw_file is a
   separate dataset named {entry}_{file stem} (see config.py).
   Only key_columns, target_column and the features are kept: the
   feature_columns list, or the columns matching feature_pattern (a glob
   such as "item-*", in file order) when the files differ in their items.
   Non-numeric responses (e.g. "X" for "Do not know", blanks) become missing.
2. drop_invalid_rows: true drops rows with a missing or out-of-range target
   or feature. Otherwise such a value is an error.
3. drop_duplicates: true drops rows identical in key_columns, target and
   features (key_columns, e.g. respondent IDs, tell records apart).
4. Convert response codes to scores (score offsets), rename the target to
   "target" and features by rename, and draw a stratified sample of
   sample_size rows if set.
5. Save data/processed/{dataset}.csv and data/had_input/{dataset}_full.csv.
"""

from fnmatch import fnmatch
from pathlib import Path

import pandas as pd

from src.config import get_dataset, parse_args, raw_files
from src.data_files import had_input_path, processed_path, save_csv, save_had_input
from src.preprocessing.utils import (
    drop_duplicate_rows,
    drop_invalid_rows,
    stratified_sample,
    summarize,
    to_scores,
)


EXCEL_SUFFIXES = {".xlsx", ".xlsm", ".xls"}


def find_raw_file(pattern: str) -> Path:
    files = raw_files(pattern)

    if len(files) != 1:
        raise ValueError(
            f"Expected one file matching {pattern}, found {len(files)}. "
            "Set one_dataset_per_file: true to use each file as a dataset."
        )

    return files[0]


def read_text_with_unquoted_commas(path: Path, column: str) -> pd.DataFrame:
    """Read a comma-separated file whose column may contain unquoted commas.

    A line with more fields than the header has commas inside that column;
    the extra fields are joined back into it without the commas.
    """

    lines = path.read_text(encoding="utf-8").splitlines()
    header = lines[0].split(",")
    position = header.index(column)
    rows = []

    for line_no, line in enumerate(lines[1:], start=2):
        fields = line.split(",")
        extra = len(fields) - len(header)

        if extra < 0:
            raise ValueError(f"{path.name} line {line_no}: too few fields.")

        rows.append([
            *fields[:position],
            "".join(fields[position:position + extra + 1]),
            *fields[position + extra + 1:],
        ])

    return pd.DataFrame(rows, columns=header)


def resolve_features(config: dict, columns: list[str]) -> list[str]:
    """feature_columns, or the columns matching feature_pattern."""

    if "feature_columns" in config:
        return config["feature_columns"]

    if "feature_pattern" not in config:
        raise KeyError("Set feature_columns or feature_pattern.")

    excluded = {config["target_column"], *config.get("key_columns", [])}
    features = [
        column for column in columns
        if fnmatch(column, config["feature_pattern"]) and column not in excluded
    ]

    if not features:
        raise KeyError(f"No column matches feature_pattern {config['feature_pattern']!r}.")

    return features


def read_raw(config: dict) -> tuple[pd.DataFrame, dict]:
    """Read the raw file and keep the key, target and feature columns.

    Returns the data and the configuration with feature_columns resolved.
    """

    path = find_raw_file(config["raw_file"])

    if path.suffix.lower() in EXCEL_SUFFIXES:
        df = pd.read_excel(
            path,
            sheet_name=config.get("sheet_name", 0),
            header=config.get("header_row", 0),
            dtype=str,
        )
    elif "unquoted_comma_column" in config:
        df = read_text_with_unquoted_commas(path, config["unquoted_comma_column"])
    else:
        df = pd.read_csv(path, dtype=str)

    print(f"Raw data shape: {df.shape}")

    config = {**config, "feature_columns": resolve_features(config, list(df.columns))}
    responses = [config["target_column"], *config["feature_columns"]]
    columns = [*config.get("key_columns", []), *responses]
    missing = [column for column in columns if column not in df.columns]

    if missing:
        raise KeyError(f"Columns not found in {path.name}: {missing}")

    df = df[columns].copy()
    df[responses] = df[responses].apply(pd.to_numeric, errors="coerce")
    print(f"Features ({len(config['feature_columns'])}): {config['feature_columns']}")

    return df, config


def preprocess(dataset: str) -> pd.DataFrame:
    print(f"\n=== {dataset}")
    df, config = read_raw(get_dataset(dataset))

    if config.get("drop_invalid_rows", False):
        df = drop_invalid_rows(df, config)

    if config.get("drop_duplicates", False):
        df = drop_duplicate_rows(df)

    df = to_scores(df.reset_index(drop=True), config)
    df = df.rename(columns=config.get("rename", {}))
    df = stratified_sample(df, config)

    summarize(df)
    save_csv(df, processed_path(dataset))
    print(f"\nSaved to: {processed_path(dataset)}")
    save_had_input(df, had_input_path(dataset))

    return df


def main() -> None:
    for dataset in parse_args("Preprocess raw datasets."):
        preprocess(dataset)


if __name__ == "__main__":
    main()
