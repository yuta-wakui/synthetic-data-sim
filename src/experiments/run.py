"""Run Experiments 1 and 2 and save per-fold scores.

    python -m src.experiments.run --config FILE [--dataset NAME ...]

Experiment 1-A: real full data, saved real CV splits (train real, test real)
Experiment 1-B: synthetic full data, new stratified CV split
                (train synthetic, test synthetic)
Experiment 2-A: per fold, train real, test real
Experiment 2-B: per fold, train synthetic (generated from the real training
                data of that fold), test real

Each condition is run for every target scheme of the dataset
(original scores, and scores grouped into classes; see targets.py).

Output: results/{data folder}/fold_scores.csv (see data_files.py). With
--dataset, only the rows of those datasets are replaced and the other rows
in the same file are kept.
"""

import warnings
from collections.abc import Iterator
import pandas as pd
from sklearn.exceptions import ConvergenceWarning
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import StratifiedKFold

from src.config import TARGET, folds, get_dataset, load_config, n_splits, parse_args
from src.data_files import data_group, results_dir, save_csv, split_dir, synthetic_path
from src.experiments.models import make_model
from src.experiments.targets import apply_scheme, schemes_for


def random_state() -> int:
    return load_config()["experiments"]["random_state"]


Fold = tuple[int, pd.DataFrame, pd.DataFrame]


def real_folds(dataset: str, scheme: str) -> Iterator[Fold]:
    """Saved real train/test splits."""

    config = get_dataset(dataset)

    for fold in folds():
        fold_dir = split_dir(dataset, fold)
        yield (
            fold,
            apply_scheme(pd.read_csv(fold_dir / "train.csv"), config, scheme),
            apply_scheme(pd.read_csv(fold_dir / "test.csv"), config, scheme),
        )


def synthetic_full_folds(dataset: str, scheme: str) -> Iterator[Fold]:
    """New stratified split of the synthetic full data (Experiment 1-B).

    The split is stratified on the classes of the given target scheme.
    """

    df = apply_scheme(
        pd.read_csv(synthetic_path(dataset)),
        get_dataset(dataset),
        scheme,
    )

    if df[TARGET].value_counts().min() < n_splits():
        raise ValueError(
            f"{dataset}: insufficient samples per class in synthetic data."
        )

    skf = StratifiedKFold(
        n_splits=n_splits(), shuffle=True, random_state=random_state()
    )

    for fold, (train_idx, test_idx) in enumerate(
        skf.split(df, df[TARGET]), start=1
    ):
        yield fold, df.iloc[train_idx], df.iloc[test_idx]


def synthetic_train_real_test_folds(dataset: str, scheme: str) -> Iterator[Fold]:
    """Synthetic training data of each fold with the real test data."""

    config = get_dataset(dataset)

    for fold, _, test_df in real_folds(dataset, scheme):
        train_df = apply_scheme(
            pd.read_csv(synthetic_path(dataset, fold)),
            config,
            scheme,
        )
        yield fold, train_df, test_df


CONDITIONS = {
    "1-A": real_folds,
    "1-B": synthetic_full_folds,
    "2-A": real_folds,
    "2-B": synthetic_train_real_test_folds,
}


def evaluate(train_df: pd.DataFrame, test_df: pd.DataFrame, model_name: str) -> dict:
    """Fit a model and return its scores on the test data."""

    if list(train_df.columns) != list(test_df.columns):
        raise ValueError("Train and test columns differ.")

    X_train, y_train = train_df.drop(columns=TARGET), train_df[TARGET]
    X_test, y_test = test_df.drop(columns=TARGET), test_df[TARGET]

    model = make_model(model_name, random_state())

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", ConvergenceWarning)
        model.fit(X_train, y_train)

    converged = not any(
        issubclass(w.category, ConvergenceWarning) for w in caught
    )
    y_pred = model.predict(X_test)

    return {
        "accuracy": accuracy_score(y_test, y_pred),
        "macro_f1": f1_score(
            y_test, y_pred, average="macro", zero_division=0
        ),
        "converged": converged,
    }


def run_dataset(dataset: str) -> list[dict]:
    rows = []
    config = get_dataset(dataset)
    runs = [
        (scheme, condition, folds)
        for scheme in schemes_for(config)
        for condition, folds in CONDITIONS.items()
    ]

    for scheme, condition, folds in runs:
        print(f"\n{dataset} {scheme} {condition}")

        for fold, train_df, test_df in folds(dataset, scheme):
            for model_name in load_config()["experiments"]["models"]:
                scores = evaluate(train_df, test_df, model_name)
                rows.append({
                    "dataset": dataset,
                    "target_scheme": scheme,
                    "n_classes": train_df[TARGET].nunique(),
                    "condition": condition,
                    "experiment": condition.split("-")[0],
                    "fold": fold,
                    "model": model_name,
                    "n_train": len(train_df),
                    "n_test": len(test_df),
                    **scores,
                })

            print(f"  fold {fold} done")

    return rows


def main() -> None:
    datasets = parse_args("Run Experiments 1 and 2.")
    groups = {data_group(d): [] for d in datasets}

    for dataset in datasets:
        groups[data_group(dataset)].append(dataset)

    for group, members in groups.items():
        output_path = results_dir(group) / "fold_scores.csv"
        results = pd.DataFrame([row for d in members for row in run_dataset(d)])

        # Keep the rows of datasets that were not run this time
        if output_path.exists():
            previous = pd.read_csv(output_path)
            kept = previous[~previous["dataset"].isin(members)]
            results = pd.concat([kept, results], ignore_index=True)

        save_csv(results, output_path)
        print(f"\nSaved to: {output_path}")


if __name__ == "__main__":
    main()
