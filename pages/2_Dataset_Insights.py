"""Dataset analysis page."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from config import DATASET_PATH
from utils.preprocessing import load_dataset
from utils.visualization import class_distribution, text_length_summary, top_terms

st.set_page_config(page_title="Dataset Insights", page_icon="📊", layout="wide")


@st.cache_data(show_spinner=False)
def get_dataset() -> pd.DataFrame:
    return load_dataset(str(DATASET_PATH))


st.title("Dataset Insights")

try:
    df = get_dataset()
    left, middle, right = st.columns(3)
    left.metric("Articles", f"{len(df):,}")
    middle.metric("Fake", f"{(df['label'] == 'fake').sum():,}")
    right.metric("Real", f"{(df['label'] == 'real').sum():,}")

    st.subheader("Class Distribution")
    st.bar_chart(class_distribution(df), x="Class", y="Articles", color="Class")

    st.subheader("Text Length Statistics")
    st.dataframe(text_length_summary(df), use_container_width=True)

    fake_tab, real_tab, sample_tab = st.tabs(["Fake Terms", "Real Terms", "Dataset Sample"])
    with fake_tab:
        st.bar_chart(top_terms(df, "fake"), x="Term", y="Frequency")
    with real_tab:
        st.bar_chart(top_terms(df, "real"), x="Term", y="Frequency")
    with sample_tab:
        st.dataframe(df[["title", "label", "raw_text"]].head(12), use_container_width=True)
except Exception as exc:
    st.error(str(exc))
