"""Access to the configuration file.

Every script requires --config, which selects the configuration file:

    python -m src.experiments.run --config configs/sample.yaml

The configuration is read only after a script has parsed its command line
(parse_args), so no module reads it at import time.
"""

import argparse
from pathlib import Path
from typing import Any

import yaml


ROOT_DIR = Path(__file__).resolve().parents[1]

# Name of the target column in processed and synthetic data
TARGET = "target"

_config: dict[str, Any] | None = None
_datasets: dict[str, dict[str, Any]] | None = None


def set_config(path: str | Path) -> None:
    """Load a configuration file (relative paths are from the project root)."""

    global _config, _datasets

    path = Path(path)
    path = path if path.is_absolute() else ROOT_DIR / path

    if not path.exists():
        raise FileNotFoundError(f"Configuration file not found: {path}")

    with path.open(encoding="utf-8") as f:
        _config = yaml.safe_load(f)

    _datasets = None


def load_config() -> dict[str, Any]:
    """The configuration loaded by set_config."""

    if _config is None:
        raise RuntimeError("No configuration loaded; run the script with --config FILE.")

    return _config


def parse_args(description: str, datasets: bool = True) -> list[str]:
    """Parse the command line, load --config and return the --dataset names.

    --config FILE      required
    --dataset NAME ... datasets to process (default: all); only if datasets
    """

    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", required=True, help="configuration file, e.g. configs/sample.yaml")

    if datasets:
        parser.add_argument("--dataset", nargs="+", help="datasets to process (default: all)")

    args = parser.parse_args()
    set_config(args.config)

    if not datasets:
        return []

    selected = args.dataset or dataset_names()
    unknown = [name for name in selected if name not in dataset_names()]

    if unknown:
        parser.error(f"unknown dataset {unknown}; available: {dataset_names()}")

    return selected


def get_path(name: str) -> Path:
    """Return an absolute path from the paths section."""

    return ROOT_DIR / load_config()["paths"][name]


def raw_files(pattern: str) -> list[Path]:
    """Raw files matching a glob pattern under paths.raw (no Excel lock files)."""

    return [
        path for path in sorted(get_path("raw").glob(pattern))
        if not path.name.startswith("~$")
    ]


def _expand_datasets() -> dict[str, dict[str, Any]]:
    """Dataset configurations, with one_dataset_per_file entries expanded.

    An entry with one_dataset_per_file: true becomes one dataset per file
    matching its raw_file, named {entry}_{file stem} (short_name: the file
    stem); every other setting is shared by these datasets.
    """

    datasets = {}

    for key, entry in load_config()["datasets"].items():
        if not entry.get("one_dataset_per_file", False):
            datasets[key] = entry
            continue

        files = raw_files(entry["raw_file"])

        if not files:
            raise FileNotFoundError(f"{key}: no file matches {entry['raw_file']}")

        for path in files:
            datasets[f"{key}_{path.stem}"] = {
                **{k: v for k, v in entry.items() if k != "one_dataset_per_file"},
                "name": f"{entry.get('name', key)} ({path.stem})",
                "short_name": path.stem,   # file names inside the data folder
                "raw_file": path.relative_to(get_path("raw")).as_posix(),
            }

    return datasets


def _all_datasets() -> dict[str, dict[str, Any]]:
    global _datasets

    if _datasets is None:
        _datasets = _expand_datasets()

    return _datasets


def get_dataset(name: str) -> dict[str, Any]:
    """Return the configuration of a dataset."""

    datasets = _all_datasets()

    if name not in datasets:
        raise KeyError(f"Unknown dataset: {name}. Available: {list(datasets)}")

    return datasets[name]


def dataset_names() -> list[str]:
    """Return the names of all datasets (one_dataset_per_file expanded)."""

    return list(_all_datasets())


def n_splits() -> int:
    return load_config()["split"]["n_splits"]


def folds() -> range:
    """Fold numbers 1..n_splits."""

    return range(1, n_splits() + 1)


def _role(role: str) -> str:
    if role not in ("target", "feature"):
        raise ValueError(f"role must be 'target' or 'feature', got {role!r}")
    return role


def valid_values(dataset: dict[str, Any], role: str) -> set[int]:
    """Return the valid raw response codes of the target or features."""

    low, high = dataset[f"{_role(role)}_valid_range"]
    return set(range(low, high + 1))


def score_offset(dataset: dict[str, Any], role: str) -> int:
    """Return the offset that converts raw codes to scores."""

    return dataset[f"{_role(role)}_score_offset"]


def score_range(dataset: dict[str, Any], role: str) -> tuple[int, int]:
    """Return the (min, max) scores of the target or features."""

    low, high = dataset[f"{_role(role)}_valid_range"]
    offset = score_offset(dataset, role)
    return low + offset, high + offset
