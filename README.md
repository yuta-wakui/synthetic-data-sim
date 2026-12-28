# Synthetic Data Simulation

## Overview

This project investigates the utility of synthetic data generated using HAD for machine learning across multiple subjective assessment datasets.

Building on our previous work on synthetic data for checklist- and rubric-based self-assessment, this project examines three aspects:

- Reproducibility of relative model performance across machine learning algorithms.
- Utility of synthetic data as training data for prediction on real data.
- Relationship between dataset characteristics and the utility of synthetic data.

## Research Questions

- **RQ1:** Can synthetic data generated using HAD reproduce machine learning model performance trends across different subjective assessment datasets?
- **RQ2:** Can models trained on synthetic data maintain predictive performance on real data across different datasets?
- **RQ3:** How do the statistical characteristics of datasets relate to the effectiveness of synthetic data?

## Method

### Experimental Design

| Experiment | Training Data | Test Data |
|---|---|---|
| Experiment 1-A | Real | Real |
| Experiment 1-B | Synthetic | Synthetic |
| Experiment 2-A | Real | Real |
| Experiment 2-B | Synthetic | Real |

Five-fold stratified cross-validation is used for performance evaluation.

- Experiment 1 uses synthetic data generated from the full real data; 1-B splits the synthetic data into folds of its own.
- Experiment 2 uses synthetic data generated exclusively from the real training data of each fold, and tests on the real test data of that fold, to prevent data leakage.

HAD outputs continuous values; they are clipped to the valid range of each variable and rounded half up to integer scores.

### Machine Learning Algorithms

scikit-learn models with default hyperparameters. Only `random_state` is set, and
`max_iter` of LR and NN is raised to 5000 so that they converge:

- Logistic Regression (LR)
- Decision Tree (DT)
- Random Forest (RF)
- Support Vector Machine (SVM)
- k-Nearest Neighbors (KNN)
- Neural Network (NN)
- Naive Bayes (NB)

### Target Schemes

- `original`: the target scores are used as classes.
- `grouped`: the scores are mapped to coarser classes by `target_classes`; run only for datasets that define it. Grouping is applied at experiment time, so HAD always receives the original scores.

### Evaluation Metrics

- Per model: accuracy and macro F1-score
- Agreement between A (real) and B (synthetic) over the models:
  - Spearman rank correlation coefficient (reproduction of the model ranking)
  - Pearson correlation coefficient
  - Mean absolute error (MAE)
  - Mean performance difference (B − A)
  - Best model under A and under B

## Requirements

- Git
- Conda (Python 3.14 is installed by `environment.yml`)
- HAD (runs in Microsoft Excel) for the synthetic data generation

## Getting Started

```bash
# Get the code
git clone https://github.com/yuta-wakui/synthetic-data-sim.git
cd synthetic-data-sim

# Create and activate the environment
conda env create -f environment.yml
conda activate synthetic-data-sim

# Check the installation
python -m pytest

# Try the first steps on the sample data
python -m src.preprocessing.preprocess --config configs/sample.yaml
python -m src.splitting.split --config configs/sample.yaml
```

The sample data are `data/raw/sample/sample_data.csv` (100 rows, 15 items scored 0–2, target `overall_score` with 4 classes). The commands above write the HAD input files to `data/had_input/sample/`; continue with step 5 of the workflow below to generate synthetic data and run the experiments.

## Workflow

Run every command from the project root with the environment activated.
Every command requires `--config FILE` and accepts `--dataset NAME ...` to
process only some of the datasets in the configuration (default: all).

### 1. Place the raw data

Put each data file in a folder under `data/raw/`, e.g. `data/raw/survey/survey.csv`.
A file must have one row per respondent and a header line (CSV) or a header
row (Excel). Several files in one folder can be used as separate datasets
(`one_dataset_per_file`).

### 2. Create a configuration file

Copy the sample configuration and edit its `datasets` section (see
[Configuration](#configuration) for every setting):

```bash
cp configs/sample.yaml configs/my_config.yaml
```

```yaml
datasets:
  survey:
    raw_file: survey/survey.csv
    target_column: overall
    feature_columns: [q1, q2, q3, q4, q5]
    target_valid_range: [1, 5]
    target_score_offset: 0
    feature_valid_range: [1, 5]
    feature_score_offset: 0
```

A configuration file that describes unpublished data should not be committed
to a public repository.

### 3. Preprocess

```bash
python -m src.preprocessing.preprocess --config configs/my_config.yaml
```

Reads and validates the raw data and writes `data/processed/{folder}/` and the
HAD input of the full data, `data/had_input/{folder}/{name}_full.csv`.

### 4. Split for cross-validation

```bash
python -m src.splitting.split --config configs/my_config.yaml
```

Writes `data/splits/{folder}/` and the HAD inputs of the training data of each
fold, `data/had_input/{folder}/{name}_fold{k}_train.csv`.

### 5. Generate synthetic data with HAD (by hand)

For each file in `data/had_input/{folder}/` (the full data and the training
data of each fold), generate synthetic data with HAD from all variables except
`ID`, with the same number of rows. Save HAD's output sheet as CSV under the
same file name in `data/had_output/{folder}/`.

The output must start with the columns `ID, v1, v2, ...` in the order of the
input variables.

### 6. Import the HAD outputs

```bash
python -m src.synthetic.import_had --config configs/my_config.yaml
```

Each output is checked against its input: columns, number of rows, and mean,
SD and correlations, which HAD reproduces exactly. A file saved from the wrong
sheet or for another input is reported and not imported. Valid outputs are
converted to scores and written to `data/synthetic/{folder}/`.

### 7. Run the experiments

```bash
python -m src.experiments.run --config configs/my_config.yaml
```

Writes the score of every model and fold to `results/{folder}/fold_scores.csv`.
With `--dataset`, only the rows of those datasets are replaced.

### 8. Summarize and compare

```bash
python -m src.experiments.compare --config configs/my_config.yaml
```

Writes `results/{folder}/summary.csv` (mean and SD over folds per model) and
`results/{folder}/comparison.csv` (agreement between A and B).

The files in `results/{folder}/` contain only scores and counts, not the
responses, so they can be shared when the data themselves cannot.

## Configuration

`configs/sample.yaml` is a commented template that runs on the sample data.
Paths are relative to the project root.

### General settings

| Key | Description |
|---|---|
| `paths.raw` | Folder of the raw data files (`raw_file` is relative to it) |
| `paths.processed`, `paths.splits`, `paths.had_input`, `paths.had_output`, `paths.synthetic` | Folders of the generated data (see [File Layout](#file-layout)) |
| `paths.results` | Folder of the experiment results |
| `split.n_splits` | Number of cross-validation folds (each target class needs at least this many samples) |
| `split.random_state` | Seed of the cross-validation split of the real data |
| `experiments.random_state` | Seed of the models and of the Experiment 1-B split of the synthetic data |
| `experiments.models` | Models to run: any of `LR`, `DT`, `RF`, `SVM`, `KNN`, `NN`, `NB` |
| `experiments.metrics` | Metrics summarized and compared: `accuracy`, `macro_f1` |

### Dataset settings

Each entry under `datasets` describes one dataset; its key is the dataset
name used with `--dataset`.

| Key | Required | Description |
|---|---|---|
| `name` | | Display name |
| `raw_file` | yes | File under `paths.raw`; a glob pattern is allowed but must match one file, unless `one_dataset_per_file` is set. CSV with a header line, or Excel (`.xlsx`, `.xlsm`, `.xls`) |
| `one_dataset_per_file` | | `true`: every file matching `raw_file` becomes a separate dataset named `{key}_{file name}`, with the same settings |
| `sheet_name`, `header_row` | | Excel only: sheet to read (default: first) and 0-based row of the column names (default: 0) |
| `target_column` | yes | Column of the target (class label) |
| `feature_columns` | yes* | List of feature columns |
| `feature_pattern` | yes* | Instead of `feature_columns`: every column matching a glob pattern (e.g. `item-*`), in file order; useful when files differ in their number of items |
| `target_valid_range`, `feature_valid_range` | yes | Valid response codes `[min, max]` of the target and of the features. HAD outputs are clipped to these ranges (after the offset) and rounded half up |
| `target_score_offset`, `feature_score_offset` | yes | Added to the codes to obtain scores (e.g. `-1` turns 1–11 into 0–10) |
| `drop_invalid_rows` | | `true`: drop rows with a missing, non-numeric or out-of-range target or feature. Default: stop with an error |
| `drop_duplicates` | | `true`: drop rows identical in `key_columns`, target and features |
| `key_columns` | | Columns that tell records apart (e.g. IDs), used only for `drop_duplicates` |
| `unquoted_comma_column` | | Column whose values may contain unquoted commas (e.g. a price `1,438`); the commas are removed |
| `rename` | | New names of feature columns, `{old: new}` |
| `sample_size`, `sample_random_state` | | Stratified random sample (by target) of this many rows, for data too large for HAD |
| `target_classes` | | Also run the `grouped` target scheme with these classes, e.g. `[[1, 2], [3, 4]]`; every score must belong to exactly one class |

\* Set either `feature_columns` or `feature_pattern`.

Columns not named in the settings (e.g. IDs or free-text answers) are ignored.

### File Layout

Generated files are divided by data folder, the first folder of `raw_file`
(e.g. `survey` for `survey/*.csv`). Inside it, files are named by the
dataset's short name: the file name with `one_dataset_per_file`, otherwise the
dataset key.

```
data/raw/{folder}/                     raw data (placed by the user)
data/processed/{folder}/{name}.csv
data/splits/{folder}/{name}/fold_{k}/{train,test}.csv
data/had_input/{folder}/{name}_full.csv, {name}_fold{k}_train.csv
data/had_output/{folder}/              HAD outputs, same file names as the inputs
data/synthetic/{folder}/{name}/full.csv, fold_{k}/train.csv
results/{folder}/fold_scores.csv, summary.csv, comparison.csv
```

## Project Structure

- `configs/sample.yaml`: Configuration template for the sample data
- `data/`: Data (only `data/raw/sample/sample_data.csv` is published)
- `src/`: Code
  - `config.py`: configuration access and the `--config` / `--dataset` options
  - `data_files.py`: file layout of all generated data
  - `preprocessing/preprocess.py`: generic preprocessing driven by the configuration
  - `splitting/split.py`: cross-validation splits
  - `synthetic/import_had.py`: validation and import of HAD outputs
  - `experiments/`: models, target schemes, experiment runner and comparison
- `results/`: Experimental results
- `tests/`: Tests
- `environment.yml`: Conda environment

## License

This project is released under the MIT License. See [LICENSE](LICENSE).
