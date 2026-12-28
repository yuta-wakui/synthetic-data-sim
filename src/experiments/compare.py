"""Summarize per-fold scores and compare real (A) with synthetic (B).

    python -m src.experiments.compare --config FILE [--dataset NAME ...]

For each data folder of the selected datasets (see data_files.py):
Inputs:  results/{group}/fold_scores.csv
Outputs: results/{group}/summary.csv     mean and SD over folds per model
         results/{group}/comparison.csv  agreement between A and B over models
"""

import pandas as pd
from scipy.stats import pearsonr, spearmanr

from src.config import load_config, parse_args
from src.data_files import data_group, results_dir


KEYS = ["dataset", "target_scheme", "experiment"]


def summarize(scores: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    """Mean and SD of each metric over folds."""

    summary = (
        scores.groupby(KEYS + ["condition", "model"])[metrics]
        .agg(["mean", "std"])
    )
    summary.columns = [f"{metric}_{stat}" for metric, stat in summary.columns]
    return summary.reset_index()


def compare_conditions(a: pd.Series, b: pd.Series) -> dict:
    """Agreement between model scores under A (real) and B (synthetic).

    a and b are mean scores indexed by model.
    """

    a, b = a.align(b, join="inner")
    diff = b - a

    return {
        "n_models": len(a),
        "pearson": pearsonr(a, b).statistic,
        "spearman": spearmanr(a, b).statistic,
        "mae": diff.abs().mean(),
        "mean_diff": diff.mean(),   # B - A; negative = synthetic is worse
        "best_model_A": a.idxmax(),
        "best_model_B": b.idxmax(),
    }


def compare(summary: pd.DataFrame, metrics: list[str]) -> pd.DataFrame:
    rows = []

    for keys, group in summary.groupby(KEYS):
        key_values = dict(zip(KEYS, keys))
        experiment = key_values["experiment"]
        by_condition = group.set_index(["condition", "model"])

        for metric in metrics:
            a = by_condition.loc[f"{experiment}-A", f"{metric}_mean"]
            b = by_condition.loc[f"{experiment}-B", f"{metric}_mean"]
            rows.append({
                **key_values,
                "metric": metric,
                **compare_conditions(a, b),
            })

    return pd.DataFrame(rows)


def main() -> None:
    datasets = parse_args("Summarize scores and compare A with B.")
    metrics = load_config()["experiments"]["metrics"]
    pd.set_option("display.width", 200)

    for group in dict.fromkeys(data_group(d) for d in datasets):
        directory = results_dir(group)
        path = directory / "fold_scores.csv"

        if not path.exists():
            print(f"\n{group}: {path} not found (skipped)")
            continue

        summary = summarize(pd.read_csv(path), metrics)
        comparison = compare(summary, metrics)

        summary.to_csv(directory / "summary.csv", index=False)
        comparison.to_csv(directory / "comparison.csv", index=False)

        print(f"\n=== {group}")
        print(comparison.round(3).to_string(index=False))
        print(f"Saved to: {directory}")


if __name__ == "__main__":
    main()
