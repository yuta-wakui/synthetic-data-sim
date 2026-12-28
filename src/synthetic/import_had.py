"""Import HAD outputs into data/synthetic.

    python -m src.synthetic.import_had --config FILE [--dataset NAME ...]

HAD outputs are saved by hand under the same names as their inputs
(data/had_output/{group}/{name}_full.csv, ..._fold{k}_train.csv; see
data_files.py). They contain an ID column followed by continuous values in
columns v1, v2, ... in the same order as the HAD input. Each output is
validated against its input, converted back to the response scale and saved
as:

    {name}_full         -> data/synthetic/{group}/{name}/full.csv
    {name}_fold{k}_train -> data/synthetic/{group}/{name}/fold_{k}/train.csv
"""

from pathlib import Path

import numpy as np
import pandas as pd

from src.config import ROOT_DIR, TARGET, folds, get_dataset, parse_args, score_range
from src.data_files import (
    had_input_dir,
    had_input_path,
    had_name,
    had_output_dir,
    save_csv,
    short_name,
    synthetic_path,
)

# Extra suffixes produced when saving from Excel (e.g. "*.xlsm.csv")
OUTPUT_SUFFIXES = [".csv", ".xlsm.csv"]


def discretize(values: pd.DataFrame, low: int, high: int) -> pd.DataFrame:
    """Convert continuous HAD output to integer scores.

    Values below low become low, values above high become high, and the
    rest are rounded half up to integers (2.5 -> 3, not banker's rounding).
    """

    clipped = values.clip(lower=low, upper=high)
    return np.floor(clipped + 0.5).astype(int)


def discretize_scores(values: pd.DataFrame, config: dict) -> pd.DataFrame:
    """Discretize the target and features with their own score ranges."""

    features = values.columns.drop(TARGET)
    result = values.copy()
    result[[TARGET]] = discretize(
        values[[TARGET]], *score_range(config, "target")
    )
    result[features] = discretize(
        values[features], *score_range(config, "feature")
    )
    return result.astype(int)


def clipped_share(values: pd.Series | pd.DataFrame, low: int, high: int) -> float:
    """Share of values outside [low, high] before discretization."""

    return float(((values < low) | (values > high)).to_numpy().mean())


# HAD output must reproduce the input's mean, SD and correlations exactly;
# a larger difference means the file was generated from other data.
MOMENT_TOLERANCE = 1e-4


class InvalidOutput(ValueError):
    """A HAD output that cannot be imported."""


def read_csv_any(path: Path) -> pd.DataFrame:
    """Read a CSV saved by Excel as UTF-8 or Shift-JIS (cp932)."""

    try:
        return pd.read_csv(path, encoding="utf-8")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="cp932")


def select_data_columns(df: pd.DataFrame, expected: list[str], name: str) -> pd.DataFrame:
    """Keep the expected data columns and drop blank-header extras.

    HAD and Excel may leave cells to the right of the data (empty cells or
    notes such as the analysis code and run time) that are read as extra
    columns with blank headers ("Unnamed: 8", ...). The data columns must
    come first and be exactly the expected ones.
    """

    head = [str(c) for c in df.columns[:len(expected)]]

    if head != expected:
        raise InvalidOutput(
            f"{name}: expected columns {expected[:3]}...{expected[-1]}, "
            f"got {head[:3]}...{head[-1] if head else ''}. "
            "Was the HAD output sheet saved?"
        )

    extra = df.columns[len(expected):]
    named = [c for c in extra if not str(c).startswith("Unnamed:")]

    if named:
        raise InvalidOutput(f"{name}: unexpected extra columns {named}.")

    return df[expected]


def check_moments(values: pd.DataFrame, source: pd.DataFrame) -> float:
    """Largest difference in mean, SD or correlation from the source."""

    diffs = [
        (values.mean().to_numpy() - source.mean().to_numpy()),
        (values.std().to_numpy() - source.std().to_numpy()),
        (values.corr().to_numpy() - source.corr().to_numpy()),
    ]
    return float(max(abs(d).max() for d in diffs))


def find_output(output_dir: Path, name: str) -> Path | None:
    """Find the HAD output file for an input name."""

    found = [
        output_dir / f"{name}{suffix}"
        for suffix in OUTPUT_SUFFIXES
        if (output_dir / f"{name}{suffix}").exists()
    ]

    if len(found) > 1:
        raise ValueError(f"Multiple HAD outputs for {name}: {found}")

    return found[0] if found else None


def import_output(dataset: str, fold: int | None) -> bool:
    """Validate, convert and save one HAD output. Return False if missing."""

    name = had_name(dataset, fold)
    output_path = synthetic_path(dataset, fold)
    had_path = find_output(had_output_dir(dataset), name)

    if had_path is None:
        print(f"  {name}: HAD output not found in {had_output_dir(dataset).relative_to(ROOT_DIR)} (skipped)")
        return False

    input_df = pd.read_csv(had_input_path(dataset, fold))
    columns = input_df.columns.drop("ID")
    expected = ["ID", *[f"v{i}" for i in range(1, len(columns) + 1)]]

    # Validate format against the HAD input
    had_df = select_data_columns(read_csv_any(had_path), expected, had_path.name)

    if len(had_df) != len(input_df):
        raise InvalidOutput(
            f"{had_path.name}: {len(had_df)} rows, "
            f"but HAD input has {len(input_df)}."
        )

    values = had_df.drop(columns="ID")

    if not all(pd.api.types.is_numeric_dtype(t) for t in values.dtypes):
        raise InvalidOutput(f"{had_path.name}: non-numeric values detected.")

    if values.isna().any().any():
        raise InvalidOutput(f"{had_path.name}: missing values detected.")

    # Validate that the output was generated from this input
    values.columns = columns
    diff = check_moments(values, input_df[columns])

    if diff > MOMENT_TOLERANCE:
        matches = [
            other.stem
            for other in sorted(had_input_dir(dataset).glob(f"{short_name(dataset)}_*.csv"))
            if other.stem != name
            and len(other_df := pd.read_csv(other)) == len(values)
            and check_moments(values, other_df[columns]) <= MOMENT_TOLERANCE
        ]
        hint = f" It matches HAD input {matches}." if matches else ""
        raise InvalidOutput(
            f"{had_path.name}: mean/SD/correlation differ from its HAD input "
            f"by {diff:.4f}, so it was not generated from {name}.csv.{hint}"
        )

    # Convert to the response scale
    config = get_dataset(dataset)
    t_low, t_high = score_range(config, "target")
    f_low, f_high = score_range(config, "feature")
    features = values.columns.drop(TARGET)
    synthetic = discretize_scores(values, config)

    save_csv(synthetic, output_path)

    counts = synthetic[TARGET].value_counts().sort_index()
    print(
        f"  {name}: {synthetic.shape} "
        f"-> {output_path.relative_to(ROOT_DIR)}"
    )
    print(
        f"    clipped: target "
        f"{clipped_share(values[TARGET], t_low, t_high):.1%} "
        f"to [{t_low}, {t_high}], features "
        f"{clipped_share(values[features], f_low, f_high):.1%} "
        f"to [{f_low}, {f_high}]"
    )
    print(f"    target: {counts.to_dict()}")

    return True


def import_dataset(dataset: str) -> list[str]:
    """Import all HAD outputs of a dataset."""

    print(f"\nDataset: {dataset}")

    parts = [None, *folds()]
    imported, errors = 0, []

    for fold in parts:
        try:
            imported += import_output(dataset, fold)
        except InvalidOutput as error:
            name = had_name(dataset, fold)
            errors.append(name)
            print(f"  {name}: NOT IMPORTED - {error}")

            if synthetic_path(dataset, fold).exists():
                print(f"    note: {synthetic_path(dataset, fold).relative_to(ROOT_DIR)} is from an earlier import")

    print(f"  Imported {imported}/{len(parts)}")

    return errors


def main() -> None:
    datasets = parse_args("Import HAD outputs into data/synthetic.")
    errors = [name for dataset in datasets for name in import_dataset(dataset)]

    if errors:
        raise SystemExit(f"\nNot imported: {errors}")


if __name__ == "__main__":
    main()
