"""Smoke tests for the fake news detection project."""

from pathlib import Path

import pandas as pd

from config import DATASET_PATH
from utils.preprocessing import clean_text, load_dataset, validate_user_text


def test_dataset_loads() -> None:
    df = load_dataset(str(DATASET_PATH))
    assert not df.empty
    assert {"real", "fake"} == set(df["label"])
    assert {"raw_text", "clean_text", "target"}.issubset(df.columns)


def test_clean_text_removes_noise() -> None:
    cleaned = clean_text("BREAKING!!! Visit https://example.com <b>Doctors</b> confirmed 123 studies.")
    assert "https" not in cleaned
    assert "doctor" in cleaned
    assert "confirm" in cleaned


def test_input_validation() -> None:
    assert not validate_user_text("12345 !!!").is_valid
    assert validate_user_text("Officials published a verified report after reviewing public hospital data.").is_valid


def test_dataset_file_exists() -> None:
    assert Path(DATASET_PATH).exists()
    assert len(pd.read_csv(DATASET_PATH)) >= 50
