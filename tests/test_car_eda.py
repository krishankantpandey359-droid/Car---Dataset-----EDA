import numpy as np
import pandas as pd
import pytest

from src.car_eda import (
    data_quality_flags,
    iqr_sensitivity_filter,
    remove_exact_duplicates,
    validate_cars,
)


@pytest.fixture
def cars():
    return pd.DataFrame({
        "Make": ["Ford", "Honda", "Toyota", "Ford", "BMW"],
        "Model": ["A", "B", "C", "A", "D"],
        "Year": [2020, 2019, 2018, 2020, 2017],
        "Engine HP": [150, 130, 170, 150, 300],
        "Engine Cylinders": [4, 4, 6, 4, 8],
        "highway MPG": [30, 35, 28, 30, 22],
        "city mpg": [22, 27, 20, 22, 15],
        "MSRP": [20000, 18000, 25000, 20000, 90000],
        "extra": [1, 2, 3, 1, 5],
    })


def test_validate_cars_rejects_missing_required_columns(cars):
    with pytest.raises(ValueError, match="Model"):
        validate_cars(cars.drop(columns=["Model"]))


def test_validate_cars_rejects_empty_data(cars):
    with pytest.raises(ValueError, match="empty"):
        validate_cars(cars.iloc[:0])


def test_quality_flags_separate_missing_invalid_and_non_positive(cars):
    cars.loc[0, "Year"] = 0
    cars.loc[1, "MSRP"] = -10
    cars["Engine HP"] = cars["Engine HP"].astype(object)
    cars.loc[2, "Engine HP"] = "not recorded"
    cars.loc[3, "highway MPG"] = np.nan
    flags = data_quality_flags(cars)
    assert flags.loc["Year", "non_positive_year"] == 1
    assert flags.loc["MSRP", "non_positive_msrp"] == 1
    assert flags.loc["Engine HP", "non_numeric_or_non_finite"] == 1
    assert flags.loc["highway MPG", "missing_values"] == 1


def test_remove_exact_duplicates_returns_copy(cars):
    duplicated = pd.concat([cars, cars.iloc[[0]]], ignore_index=True)
    cleaned = remove_exact_duplicates(duplicated)
    assert len(cleaned) == len(cars) - 1
    assert len(duplicated) == len(cars) + 1


def test_iqr_filter_keeps_original_and_flags_extreme_value():
    frame = pd.DataFrame({
        "HP": [100, 110, 120, 130, 140, 1000],
        "Price": [10000, 11000, 12000, 13000, 14000, 90000],
    })
    filtered, mask = iqr_sensitivity_filter(frame, columns=("HP", "Price"))
    assert mask.sum() == 1 and len(filtered) == 5 and len(frame) == 6


def test_iqr_filter_default_columns_match_source_schema(cars):
    filtered, mask = iqr_sensitivity_filter(cars)
    assert mask.index.equals(cars.index)
    assert len(filtered) + int(mask.sum()) == len(cars)
    assert len(cars.columns.intersection(["Engine HP", "MSRP"])) == 2


def test_iqr_filter_rejects_missing_columns(cars):
    with pytest.raises(ValueError, match="Missing IQR columns"):
        iqr_sensitivity_filter(cars, columns=("not_a_column",))


def test_iqr_filter_rejects_invalid_multiplier(cars):
    with pytest.raises(ValueError, match="finite positive"):
        iqr_sensitivity_filter(cars, multiplier=float("inf"))


def test_iqr_filter_rejects_invalid_numeric_values():
    frame = pd.DataFrame({"HP": [100, 110, np.nan], "Price": [10000, 11000, 12000]})
    with pytest.raises(ValueError, match="finite numeric"):
        iqr_sensitivity_filter(frame, columns=("HP", "Price"))

@pytest.mark.parametrize("multiplier", [True, False, "1.5", None])
def test_iqr_filter_rejects_boolean_and_non_numeric_multiplier(cars, multiplier):
    with pytest.raises(ValueError, match="boolean or non-numeric"):
        iqr_sensitivity_filter(cars, multiplier=multiplier)




def test_validate_cars_rejects_duplicate_column_names(cars):
    cars.columns = list(cars.columns[:-1]) + ["Make"]
    with pytest.raises(ValueError, match="duplicate column names"):
        validate_cars(cars)


def test_data_quality_flags_do_not_mutate_input(cars):
    original = cars.copy(deep=True)
    data_quality_flags(cars)
    pd.testing.assert_frame_equal(cars, original)


def test_data_quality_flags_separate_missing_from_invalid(cars):
    cars["Engine HP"] = cars["Engine HP"].astype(object)
    cars.loc[0, "Engine HP"] = None
    cars.loc[1, "Engine HP"] = "not recorded"
    flags = data_quality_flags(cars)
    assert flags.loc["Engine HP", "missing_values"] == 1
    assert flags.loc["Engine HP", "non_numeric_or_non_finite"] == 1


def test_iqr_filter_rejects_infinite_values():
    frame = pd.DataFrame({"HP": [100, 110, float("inf")], "Price": [10000, 11000, 12000]})
    with pytest.raises(ValueError, match="finite numeric"):
        iqr_sensitivity_filter(frame, columns=("HP", "Price"))


def test_dataset_manifest_fingerprints_exact_csv_bytes(tmp_path, cars):
    import hashlib
    import json

    from src.car_eda import write_dataset_manifest

    source = tmp_path / "cars.csv"
    target = tmp_path / "artifacts" / "dataset_manifest.json"
    cars.to_csv(source, index=False)

    manifest = write_dataset_manifest(
        source,
        target,
        source_type="local_file",
        source_reference=None,
        dataset_version=None,
    )

    payload = source.read_bytes()
    saved = json.loads(target.read_text(encoding="utf-8"))
    assert manifest == saved
    assert saved["file_size_bytes"] == len(payload)
    assert saved["sha256"] == hashlib.sha256(payload).hexdigest()
    assert saved["rows"] == len(cars)
    assert saved["columns"] == cars.columns.tolist()
    assert saved["dataset_version"] is None
    assert saved["retrieval_date"] is None


def test_dataset_manifest_rejects_invalid_source_type_and_missing_file(tmp_path):
    from src.car_eda import build_dataset_manifest

    with pytest.raises(FileNotFoundError):
        build_dataset_manifest(tmp_path / "missing.csv", source_type="local_file")

    invalid = tmp_path / "cars.csv"
    pd.DataFrame({"Make": ["A"]}).to_csv(invalid, index=False)
    with pytest.raises(ValueError, match="missing required columns"):
        build_dataset_manifest(invalid, source_type="local_file")

    valid = tmp_path / "valid.csv"
    pd.DataFrame({
        "Make": ["A"], "Model": ["M"], "Year": [2020],
        "Engine HP": [100], "MSRP": [10000],
    }).to_csv(valid, index=False)
    with pytest.raises(ValueError, match="source_type"):
        build_dataset_manifest(valid, source_type=" ")



@pytest.mark.parametrize("source_type", ["local_file", "colab_upload", "environment_override"])
def test_dataset_manifest_does_not_claim_kaggle_licence_for_unverified_sources(
    tmp_path, cars, source_type
):
    from src.car_eda import build_dataset_manifest

    source = tmp_path / "cars.csv"
    cars.to_csv(source, index=False)

    manifest = build_dataset_manifest(source, source_type=source_type)

    assert manifest["original_publisher"] is None
    assert manifest["source_reference"] is None
    assert manifest["dataset_version"] is None
    assert manifest["licence_status"].startswith("unknown;")


def test_dataset_manifest_records_kaggle_reference_only_for_pinned_source(tmp_path, cars):
    from src.car_eda import build_dataset_manifest

    source = tmp_path / "cars.csv"
    cars.to_csv(source, index=False)

    manifest = build_dataset_manifest(
        source,
        source_type="kaggle_versioned",
        source_reference="CooperUnion/cardataset/versions/1",
        dataset_version=1,
    )

    assert manifest["original_publisher"] == "CooperUnion"
    assert manifest["source_reference"] == "CooperUnion/cardataset/versions/1"
    assert manifest["dataset_version"] == 1
    assert "Kaggle dataset page" in manifest["licence_status"]


def test_dataset_manifest_requires_reference_for_kaggle_and_rejects_version_elsewhere(
    tmp_path, cars
):
    from src.car_eda import build_dataset_manifest

    source = tmp_path / "cars.csv"
    cars.to_csv(source, index=False)

    with pytest.raises(ValueError, match="source_reference is required"):
        build_dataset_manifest(source, source_type="kaggle_versioned")

    with pytest.raises(ValueError, match="only valid for kaggle_versioned"):
        build_dataset_manifest(source, source_type="local_file", dataset_version=1)
