"""About page."""

from __future__ import annotations

import streamlit as st

st.set_page_config(page_title="About", page_icon="ℹ️", layout="wide")

st.title("About")
st.write(
    "This application demonstrates a complete NLP classification workflow for detecting fake news. "
    "It uses reusable preprocessing, TF-IDF feature extraction, model comparison, hyperparameter search, "
    "cross-validation, persisted model artifacts, and a Streamlit dashboard for inference and analysis."
)

st.subheader("Technologies")
st.write("Python, Streamlit, Pandas, NumPy, Scikit-learn, Joblib, TF-IDF, Logistic Regression, Multinomial Naive Bayes, and Linear SVM.")

st.subheader("Project Structure")
st.code(
    """
app.py
train.py
predict.py
config.py
data/news_dataset.csv
models/
utils/
pages/
tests/
README.md
requirements.txt
    """.strip(),
    language="text",
)

st.subheader("Future Improvements")
st.write(
    "Use a larger external dataset such as ISOT or WELFake, add transformer embeddings, calibrate SVM probabilities, "
    "monitor drift, and deploy with scheduled retraining."
)
