"""Visualization data builders for the Streamlit app."""

from __future__ import annotations

from collections import Counter

import pandas as pd


def class_distribution(df: pd.DataFrame) -> pd.DataFrame:
    """Return class counts for charting."""
    counts = df["label"].str.title().value_counts().rename_axis("Class").reset_index(name="Articles")
    return counts


def text_length_summary(df: pd.DataFrame) -> pd.DataFrame:
    """Return text-length statistics by class."""
    summary = df.copy()
    summary["Word Count"] = summary["raw_text"].str.split().str.len()
    return summary.groupby(summary["label"].str.title())["Word Count"].agg(["count", "mean", "median", "max"]).round(2)


def top_terms(df: pd.DataFrame, label: str, limit: int = 20) -> pd.DataFrame:
    """Return the most common cleaned terms for a class."""
    terms: Counter[str] = Counter()
    subset = df[df["label"].str.lower() == label.lower()]
    for text in subset["clean_text"]:
        terms.update(text.split())
    return pd.DataFrame(terms.most_common(limit), columns=["Term", "Frequency"])
