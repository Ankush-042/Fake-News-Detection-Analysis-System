"""Streamlit entry point for the Fake News Detection & Analysis System."""

from __future__ import annotations

import streamlit as st

from config import DATASET_PATH, METRICS_PATH, MODEL_PATH

st.set_page_config(
    page_title="Fake News Detection & Analysis",
    page_icon="📰",
    layout="wide",
    initial_sidebar_state="expanded",
)

st.markdown(
    """
    <style>
    .block-container {padding-top: 2rem; padding-bottom: 2rem;}
    [data-testid="stMetric"] {
        border: 1px solid rgba(128, 128, 128, .22);
        border-radius: 8px;
        padding: 14px 16px;
        background: rgba(128, 128, 128, .06);
    }
    .status-badge {
        display: inline-block;
        border-radius: 999px;
        padding: 0.35rem 0.75rem;
        font-weight: 700;
        border: 1px solid rgba(128, 128, 128, .25);
    }
    .real {background: rgba(46, 204, 113, .16); color: #1e8e4d;}
    .fake {background: rgba(231, 76, 60, .16); color: #c0392b;}
    </style>
    """,
    unsafe_allow_html=True,
)

st.title("Fake News Detection & Analysis System")
st.caption("End-to-end NLP classifier with TF-IDF, model comparison, evaluation, and real-time Streamlit inference.")

if not DATASET_PATH.exists():
    st.error("Dataset is missing. Add `data/news_dataset.csv` and run `python train.py`.")
elif not MODEL_PATH.exists() or not METRICS_PATH.exists():
    st.warning("Model artifacts are not available yet. Run `python train.py`, then refresh this app.")
else:
    st.success("Model artifacts loaded. Use the sidebar pages for detection, insights, and performance.")

left, middle, right = st.columns(3)
left.metric("Pipeline", "TF-IDF + ML")
middle.metric("Models Compared", "3")
right.metric("Deployment", "Streamlit")

st.subheader("What This App Does")
st.write(
    "This project classifies news text as Real or Fake using a complete machine-learning workflow: "
    "dataset validation, preprocessing, TF-IDF feature extraction, model selection, evaluation, persistence, "
    "and real-time prediction through a Streamlit interface."
)

st.subheader("Workflow")
st.write("Load dataset → clean text → split data → vectorize training text → train candidate models → evaluate → save the best model → predict new articles.")

with st.expander("Included safeguards"):
    st.write(
        "The prediction flow validates empty, short, numeric-only, punctuation-only, and sparse text. "
        "Training avoids leakage by splitting data before the vectorizer is fit inside each pipeline."
    )
