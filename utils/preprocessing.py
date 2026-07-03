"""Text loading and preprocessing helpers."""

from __future__ import annotations

import html
import re
import string
from dataclasses import dataclass

import pandas as pd
from sklearn.feature_extraction.text import ENGLISH_STOP_WORDS

TOKEN_PATTERN = re.compile(r"[a-z][a-z']+")
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
HTML_PATTERN = re.compile(r"<.*?>")
SPACE_PATTERN = re.compile(r"\s+")

NEGATION_WORDS = {"no", "nor", "not", "never", "without"}
STOP_WORDS = set(ENGLISH_STOP_WORDS) - NEGATION_WORDS


@dataclass(frozen=True)
class ValidationResult:
    """Basic validation outcome for user-submitted text."""

    is_valid: bool
    message: str = ""


def simple_lemma(token: str) -> str:
    """Apply lightweight lemmatization without external downloads."""
    if len(token) > 5 and token.endswith("ies"):
        return f"{token[:-3]}y"
    if len(token) > 5 and token.endswith("ing"):
        return token[:-3]
    if len(token) > 4 and token.endswith("ed"):
        return token[:-2]
    if len(token) > 4 and token.endswith("s") and not token.endswith("ss"):
        return token[:-1]
    return token


def clean_text(text: str) -> str:
    """Normalize raw article text for TF-IDF feature extraction."""
    if not isinstance(text, str):
        return ""

    normalized = html.unescape(text)
    normalized = URL_PATTERN.sub(" ", normalized)
    normalized = HTML_PATTERN.sub(" ", normalized)
    normalized = normalized.lower()
    normalized = normalized.translate(str.maketrans({char: " " for char in string.punctuation}))
    normalized = re.sub(r"\b\d+\b", " ", normalized)
    normalized = SPACE_PATTERN.sub(" ", normalized).strip()

    tokens = TOKEN_PATTERN.findall(normalized)
    filtered = [simple_lemma(token) for token in tokens if token not in STOP_WORDS and len(token) > 2]
    return " ".join(filtered)


def combine_text_columns(df: pd.DataFrame) -> pd.Series:
    """Combine title and body fields when both are present."""
    title = df["title"].fillna("") if "title" in df.columns else ""
    text = df["text"].fillna("") if "text" in df.columns else ""
    return (title.astype(str) + " " + text.astype(str)).str.strip()


def load_dataset(path: str) -> pd.DataFrame:
    """Load, validate, clean, and deduplicate a labeled news dataset."""
    df = pd.read_csv(path)
    required = {"title", "text", "label"}
    missing = required - set(df.columns)
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(sorted(missing))}")

    df = df.dropna(subset=["label"]).copy()
    df["label"] = df["label"].astype(str).str.lower().str.strip()
    df = df[df["label"].isin({"real", "fake"})]
    df["raw_text"] = combine_text_columns(df)
    df["clean_text"] = df["raw_text"].map(clean_text)
    df = df[df["clean_text"].str.len() > 20]
    df = df.drop_duplicates(subset=["clean_text"]).reset_index(drop=True)
    df["target"] = df["label"].map({"fake": 0, "real": 1}).astype(int)
    return df


def validate_user_text(text: str) -> ValidationResult:
    """Validate user input before prediction."""
    if not text or not text.strip():
        return ValidationResult(False, "Paste a headline or article before running detection.")
    if len(text.strip()) < 40:
        return ValidationResult(False, "Please provide a little more context, at least 40 characters.")
    if not re.search(r"[A-Za-z]", text):
        return ValidationResult(False, "The input must contain readable news text, not only symbols or numbers.")
    cleaned = clean_text(text)
    if len(cleaned.split()) < 5:
        return ValidationResult(False, "The text is too sparse after cleaning to classify reliably.")
    return ValidationResult(True)
