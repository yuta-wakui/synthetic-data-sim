"""File layout of the data produced by the pipeline.

Files are grouped by data folder, like data/raw: {group} is the first folder
of the dataset's raw_file (e.g. survey for survey/*.csv), and {name} is the dataset's short name
(the file stem with one_dataset_per_file, otherwise the dataset name).

    data/processed/{group}/{name}.csv                preprocessed real data
    data/splits/{group}/{name}/fold_{k}/             real CV splits
        train.csv, test.csv, train_indices.csv, test_indices.csv
    data/had_input/{group}/{name}_full.csv           HAD input (with ID)
    data/had_input/{group}/{name}_fold{k}_train.csv
    data/had_output/{group}/{name}_full.csv          HAD output, saved by hand
    data/had_output/{group}/{name}_fold{k}_train.csv   (same file names)
    data/synthetic/{group}/{name}/full.csv           synthetic data (scores)
    data/synthetic/{group}/{name}/fold_{k}/train.csv
    results/{group}/fold_scores.csv                  experiment results
    results/{group}/summary.csv, comparison.csv

A raw_file without a folder uses the dataset name as its group.
fold=None means the full data; fold=k means the training data of fold k.
"""

from collections.abc import Iterable
from pathlib import Path

import pandas as pd

from src.config import get_dataset, get_path


def data_group(dataset: str) -> str:
    """Data folder of a dataset (first folder of its raw_file)."""

    parts = Path(get_dataset(dataset)["raw_file"]).parts
    return parts[0] if len(parts) > 1 else dataset


def short_name(dataset: str) -> str:
    """Name of the dataset's files inside its data folder."""

    return get_dataset(dataset).get("short_name", dataset)


def _folder(kind: str, dataset: str) -> Path:
    return get_path(kind) / data_group(dataset)


def processed_path(dataset: str) -> Path:
    return _folder("processed", dataset) / f"{short_name(dataset)}.csv"


def split_dir(dataset: str, fold: int) -> Path:
    return _folder("splits", dataset) / short_name(dataset) / f"fold_{fold}"


def had_name(dataset: str, fold: int | None = None) -> str:
    """Base name of a HAD input/output file."""

    name = short_name(dataset)
    return f"{name}_full" if fold is None else f"{name}_fold{fold}_train"


def had_input_dir(dataset: str) -> Path:
    return _folder("had_input", dataset)


def had_output_dir(dataset: str) -> Path:
    return _folder("had_output", dataset)


def had_input_path(dataset: str, fold: int | None = None) -> Path:
    return had_input_dir(dataset) / f"{had_name(dataset, fold)}.csv"


def synthetic_path(dataset: str, fold: int | None = None) -> Path:
    base = _folder("synthetic", dataset) / short_name(dataset)
    return base / "full.csv" if fold is None else base / f"fold_{fold}" / "train.csv"


def results_dir(group: str) -> Path:
    return get_path("results") / group


def save_csv(df: pd.DataFrame, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(path, index=False)


def save_had_input(
    df: pd.DataFrame,
    path: Path,
    ids: Iterable[int] | None = None,
) -> None:
    """Save a dataset with a leading ID column as input for HAD.

    IDs are 1-based row numbers of the processed dataset. When ids is
    omitted, the rows are numbered 1..len(df).
    """

    ids = range(1, len(df) + 1) if ids is None else list(ids)

    if len(ids) != len(df):
        raise ValueError("Number of IDs does not match number of rows.")

    had_df = df.reset_index(drop=True)
    had_df.insert(0, "ID", ids)
    save_csv(had_df, path)

    print(f"Saved HAD input to: {path}")
