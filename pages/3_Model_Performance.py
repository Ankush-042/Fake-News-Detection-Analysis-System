"""Model performance page."""

from __future__ import annotations

import joblib
import pandas as pd
import streamlit as st

from config import METRICS_PATH

st.set_page_config(page_title="Model Performance", page_icon="📈", layout="wide")


@st.cache_data(show_spinner=False)
def load_metrics() -> dict:
    return joblib.load(METRICS_PATH)


st.title("Model Performance")

try:
    metrics = load_metrics()
    best = metrics["best_metrics"]

    st.caption(f"Best selected model: {metrics['best_model']}")
    a, p, r, f = st.columns(4)
    a.metric("Accuracy", f"{best['accuracy'] * 100:.2f}%")
    p.metric("Precision", f"{best['precision'] * 100:.2f}%")
    r.metric("Recall", f"{best['recall'] * 100:.2f}%")
    f.metric("F1 Score", f"{best['f1'] * 100:.2f}%")

    st.subheader("Model Comparison")
    comparison = pd.DataFrame(metrics["model_results"])
    st.dataframe(
        comparison[["model_name", "accuracy", "precision", "recall", "f1", "cv_f1_mean", "cv_f1_std", "roc_auc"]],
        use_container_width=True,
    )

    st.subheader("Confusion Matrix")
    cm = pd.DataFrame(best["confusion_matrix"], index=["Actual Fake", "Actual Real"], columns=["Pred Fake", "Pred Real"])
    st.dataframe(cm, use_container_width=True)

    if best.get("roc_curve"):
        st.subheader("ROC Curve")
        roc = pd.DataFrame(best["roc_curve"])
        st.line_chart(roc, x="fpr", y="tpr")

    with st.expander("Best Parameters"):
        st.json(best["best_params"])

    with st.expander("Classification Report"):
        st.json(best["classification_report"])
except Exception as exc:
    st.error(f"Performance artifacts are unavailable. Run `python train.py` first. Details: {exc}")
