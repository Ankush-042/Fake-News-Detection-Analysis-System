"""Prediction service for saved fake-news models."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import joblib
import numpy as np

from config import LABELS, METRICS_PATH, MODEL_PATH
from utils.preprocessing import clean_text, validate_user_text


@dataclass(frozen=True)
class PredictionResult:
    """Structured prediction result used by Streamlit and tests."""

    label: str
    confidence: float
    probabilities: dict[str, float]
    explanation: str
    cleaned_text: str


class FakeNewsPredictor:
    """Load persisted artifacts and classify news text."""

    def __init__(self, model_path: Path = MODEL_PATH, metrics_path: Path = METRICS_PATH) -> None:
        if not model_path.exists():
            raise FileNotFoundError("Model file not found. Run `python train.py` first.")
        self.model: Any = joblib.load(model_path)
        self.metrics = joblib.load(metrics_path) if metrics_path.exists() else {}

    def _probabilities(self, cleaned_text: str) -> dict[str, float]:
        if hasattr(self.model, "predict_proba"):
            probs = self.model.predict_proba([cleaned_text])[0]
            return {LABELS[index]: float(value) for index, value in enumerate(probs)}
        if hasattr(self.model, "decision_function"):
            decision = float(self.model.decision_function([cleaned_text])[0])
            real_probability = float(1 / (1 + np.exp(-decision)))
            return {"Fake": 1 - real_probability, "Real": real_probability}
        label = int(self.model.predict([cleaned_text])[0])
        return {name: 1.0 if index == label else 0.0 for index, name in LABELS.items()}

    def predict(self, text: str) -> PredictionResult:
        validation = validate_user_text(text)
        if not validation.is_valid:
            raise ValueError(validation.message)

        cleaned = clean_text(text)
        probabilities = self._probabilities(cleaned)
        label = max(probabilities, key=probabilities.get)
        confidence = probabilities[label]

        if confidence < 0.6:
            explanation = "The model found mixed signals, so treat this result as uncertain and verify with trusted sources."
        elif label == "Real":
            explanation = "The language patterns are more consistent with authentic news articles in the training data."
        else:
            explanation = "The language patterns are more consistent with misleading or fabricated news in the training data."

        return PredictionResult(
            label=label,
            confidence=confidence,
            probabilities=probabilities,
            explanation=explanation,
            cleaned_text=cleaned,
        )
