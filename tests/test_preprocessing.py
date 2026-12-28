import pandas as pd

from src.data_files import had_name, save_had_input
from src.preprocessing.preprocess import read_text_with_unquoted_commas


def test_unquoted_commas_are_joined_into_their_column(tmp_path):
    path = tmp_path / "raw.dat"
    path.write_text(
        "id,price,place,score\n"
        "1,120,Tokyo,4\n"
        "2,1,438,Paris,3\n"          # price "1,438" split by the comma
        "3,1,234,567,Rome,5\n",      # two separators
        encoding="utf-8",
    )

    df = read_text_with_unquoted_commas(path, "price")

    assert df["price"].tolist() == ["120", "1438", "1234567"]
    assert df["place"].tolist() == ["Tokyo", "Paris", "Rome"]
    assert df["score"].tolist() == ["4", "3", "5"]


def test_file_layout_groups_by_data_folder(tmp_path):
    import yaml

    from src import config as cfg
    from src.data_files import had_input_path, processed_path, split_dir, synthetic_path

    (tmp_path / "raw" / "multi").mkdir(parents=True)
    (tmp_path / "raw" / "multi" / "01_a.csv").write_text("y,x\n1,1\n", encoding="utf-8")
    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "paths": {k: str(tmp_path / k) for k in ["raw", "processed", "splits", "had_input", "synthetic"]},
        "datasets": {
            "single": {"raw_file": "single/data.csv"},
            "multi": {"raw_file": "multi/*.csv", "one_dataset_per_file": True},
        },
    }), encoding="utf-8")
    cfg.set_config(path)

    assert had_name("single") == "single_full"
    assert had_name("multi_01_a", 3) == "01_a_fold3_train"
    assert processed_path("single") == tmp_path / "processed" / "single" / "single.csv"
    assert processed_path("multi_01_a") == tmp_path / "processed" / "multi" / "01_a.csv"
    assert split_dir("multi_01_a", 2) == tmp_path / "splits" / "multi" / "01_a" / "fold_2"
    assert had_input_path("multi_01_a") == tmp_path / "had_input" / "multi" / "01_a_full.csv"
    assert synthetic_path("multi_01_a", 1) == tmp_path / "synthetic" / "multi" / "01_a" / "fold_1" / "train.csv"


def test_save_had_input_adds_given_ids(tmp_path):
    df = pd.DataFrame({"target": [1, 2], "x": [3, 4]}, index=[7, 9])
    path = tmp_path / "had.csv"

    save_had_input(df, path, ids=[8, 10])

    saved = pd.read_csv(path)
    assert saved.columns.tolist() == ["ID", "target", "x"]
    assert saved["ID"].tolist() == [8, 10]


def test_feature_pattern_selects_matching_columns_in_file_order():
    from src.preprocessing.preprocess import resolve_features

    config = {"target_column": "item-0", "feature_pattern": "item-*", "key_columns": ["ID"]}
    columns = ["ID", "item-0", "length", "item-2", "item-10", "item-1"]

    assert resolve_features(config, columns) == ["item-2", "item-10", "item-1"]


def test_one_dataset_per_file(tmp_path):
    import yaml

    from src import config as cfg

    (tmp_path / "raw" / "multi").mkdir(parents=True)
    for name in ["01_a.csv", "02_b.csv"]:
        (tmp_path / "raw" / "multi" / name).write_text("y,x\n1,1\n", encoding="utf-8")

    path = tmp_path / "config.yaml"
    path.write_text(yaml.safe_dump({
        "paths": {"raw": str(tmp_path / "raw")},
        "datasets": {
            "single": {"raw_file": "single.csv"},
            "multi": {"name": "Multi", "raw_file": "multi/*.csv", "one_dataset_per_file": True},
        },
    }, sort_keys=False), encoding="utf-8")
    cfg.set_config(path)

    assert cfg.dataset_names() == ["single", "multi_01_a", "multi_02_b"]
    assert cfg.get_dataset("multi_02_b")["raw_file"] == "multi/02_b.csv"
    assert cfg.get_dataset("multi_02_b")["name"] == "Multi (02_b)"
    assert "one_dataset_per_file" not in cfg.get_dataset("multi_01_a")
