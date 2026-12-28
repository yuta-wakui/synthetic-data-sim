"""Create stratified cross-validation splits of the processed real data.

    python -m src.splitting.split --config FILE [--dataset NAME ...]

Outputs per fold: data/splits/{dataset}/fold_{k}/ (train, test and their
row indices) and the HAD input data/had_input/{dataset}_fold{k}_train.csv.
"""

import pandas as pd
from sklearn.model_selection import StratifiedKFold

from src.config import TARGET, load_config, n_splits, parse_args
from src.data_files import had_input_path, processed_path, save_csv, save_had_input, split_dir


def split_dataset(dataset: str) -> None:
    df = pd.read_csv(processed_path(dataset))
    y = df[TARGET]

    counts = y.value_counts().sort_index()
    small = counts[counts < n_splits()]

    if not small.empty:
        raise ValueError(
            f"{dataset}: stratified {n_splits()}-fold splitting needs at least "
            f"{n_splits()} samples per target class; too few in {small.to_dict()}. "
            "Group small classes or drop them (target_valid_range with drop_invalid_rows)."
        )

    skf = StratifiedKFold(
        n_splits=n_splits(),
        shuffle=True,
        random_state=load_config()["split"]["random_state"],
    )

    print(f"\nDataset: {dataset}")
    print(f"Total samples: {len(df)}")

    test_indices = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(df, y), start=1):
        train_df = df.iloc[train_idx]
        test_df = df.iloc[test_idx]
        test_indices.extend(test_idx.tolist())

        fold_dir = split_dir(dataset, fold)
        save_csv(train_df, fold_dir / "train.csv")
        save_csv(test_df, fold_dir / "test.csv")
        save_csv(pd.DataFrame({"index": train_idx}), fold_dir / "train_indices.csv")
        save_csv(pd.DataFrame({"index": test_idx}), fold_dir / "test_indices.csv")

        # Training data with the 1-based IDs of the processed data
        save_had_input(train_df, had_input_path(dataset, fold), ids=train_idx + 1)

        print(f"Fold {fold}: Train = {len(train_df)}, Test = {len(test_df)}")

    # Each sample appears in exactly one test set
    assert sorted(test_indices) == list(range(len(df)))

    print(f"Saved to: {split_dir(dataset, 1).parent}")


def main() -> None:
    for dataset in parse_args("Create cross-validation splits."):
        split_dataset(dataset)


if __name__ == "__main__":
    main()
