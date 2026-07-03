"""Real-time fake news detection page."""

from __future__ import annotations

import streamlit as st

from predict import FakeNewsPredictor

st.set_page_config(page_title="News Detection", page_icon="🔎", layout="wide")

st.markdown(
    """
    <style>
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


@st.cache_resource(show_spinner=False)
def load_predictor() -> FakeNewsPredictor:
    return FakeNewsPredictor()


st.title("News Detection")
st.caption("Paste a headline or article and run the saved model.")

sample = (
    "Government health officials announced a new public vaccination schedule after peer-reviewed "
    "studies showed improved protection during the latest seasonal outbreak."
)

article = st.text_area(
    "News text",
    value="",
    placeholder=sample,
    height=240,
)

col_a, col_b = st.columns([1, 1])
detect = col_a.button("Detect News", type="primary", use_container_width=True)
clear = col_b.button("Clear", use_container_width=True)

if clear:
    st.rerun()

if detect:
    try:
        predictor = load_predictor()
        result = predictor.predict(article)
        badge_class = "real" if result.label == "Real" else "fake"
        icon = "✅" if result.label == "Real" else "❌"

        st.markdown(
            f'<span class="status-badge {badge_class}">{icon} {result.label.upper()} NEWS</span>',
            unsafe_allow_html=True,
        )
        st.metric("Confidence", f"{result.confidence * 100:.2f}%")
        st.progress(result.confidence)
        st.write(result.explanation)

        st.subheader("Probability Distribution")
        fake_prob = result.probabilities.get("Fake", 0.0)
        real_prob = result.probabilities.get("Real", 0.0)
        left, right = st.columns(2)
        left.metric("Fake", f"{fake_prob * 100:.2f}%")
        right.metric("Real", f"{real_prob * 100:.2f}%")

        with st.expander("Cleaned text used by the model"):
            st.write(result.cleaned_text)
    except Exception as exc:
        st.error(str(exc))
