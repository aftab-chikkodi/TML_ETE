"""Dataset-specific verification tests for the prepared 3-class HelpWord dataset."""

import csv
from pathlib import Path

import pandas as pd

from config.settings import AUDIO_CONFIG, PATHS
from src.preprocessing import extract_mfcc_from_file


def test_prepared_dataset_counts_and_files_exist():
    manifest_path = PATHS.dataset_dir / "manifest.csv"
    assert manifest_path.exists()

    df = pd.read_csv(manifest_path)
    valid = df[df["split"] != "excluded"]
    excluded = df[df["split"] == "excluded"]

    assert len(valid) == 220
    assert valid["class_label"].value_counts().to_dict() == {
        "BACHAAO": 20,
        "BACKGROUND": 100,
        "NOISE": 100,
    }
    assert len(excluded) == 1
    assert excluded.iloc[0]["filename"] == "spk01_1797088472_001.wav"
    assert excluded.iloc[0]["processing_status"] == "EXCLUDED_SILENT"

    # Confirm all 220 raw and processed files exist and no duplicate hashes exist
    assert valid["sha256_hash"].nunique() == 220
    for rel_path in valid["local_file_path"]:
        assert (PATHS.base_dir / rel_path).is_file()
    for proc_path in valid["processed_file_path"]:
        assert (PATHS.base_dir / proc_path).is_file()


def test_speaker_and_group_leakage_is_zero():
    splits_dir = PATHS.dataset_dir / "splits"
    split_dfs = {
        name: pd.read_csv(splits_dir / f"{name}.csv")
        for name in ("train", "validation", "test")
    }

    assert len(split_dfs["train"]) == 154
    assert len(split_dfs["validation"]) == 33
    assert len(split_dfs["test"]) == 33

    groups = {k: set(df["group_id"]) for k, df in split_dfs.items()}
    assert not (groups["train"] & groups["validation"])
    assert not (groups["train"] & groups["test"])
    assert not (groups["validation"] & groups["test"])

    known_spks = {
        k: {s for s in df["speaker_id"].dropna().astype(str) if s and s != "unknown_user"}
        for k, df in split_dfs.items()
    }
    assert not (known_spks["train"] & known_spks["validation"])
    assert not (known_spks["train"] & known_spks["test"])
    assert not (known_spks["validation"] & known_spks["test"])

    # Verify unknown_user group stays strictly in train
    for split_name in ("validation", "test"):
        spks = set(split_dfs[split_name]["speaker_id"].dropna().astype(str))
        assert "unknown_user" not in spks

    # Verify validation and test processed folders contain zero augmented files
    for split_name in ("validation", "test"):
        aug_files = [
            p for p in (PATHS.processed_dir / split_name).rglob("*.wav") if "_aug" in p.name
        ]
        assert aug_files == []


def test_mfcc_extraction_across_all_three_classes():
    splits_dir = PATHS.dataset_dir / "splits"
    test_df = pd.read_csv(splits_dir / "test.csv")
    expected_shape = (AUDIO_CONFIG.n_mfcc, AUDIO_CONFIG.expected_num_frames, 1)

    for cls_name in ("BACHAAO", "BACKGROUND", "NOISE"):
        sample_row = test_df[test_df["class_label"] == cls_name].iloc[0]
        feat = extract_mfcc_from_file(PATHS.base_dir / sample_row["local_file_path"])
        assert feat.shape == expected_shape


def test_license_and_readme_documentation_complete():
    lic_text = (PATHS.dataset_dir / "SOURCE_AND_LICENSE.md").read_text(encoding="utf-8")
    assert "CC BY-NC-SA 4.0" in lic_text
    assert "CC BY 4.0" in lic_text
    assert "CC BY-NC 3.0" in lic_text
    assert (PATHS.dataset_dir / "DATASET_README.md").exists()
    assert (PATHS.outputs_dir / "dataset_validation_summary.json").exists()
