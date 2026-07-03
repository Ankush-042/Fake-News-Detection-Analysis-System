"""Model evaluation helpers."""

from __future__ import annotations

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
    roc_curve,
)


def get_scores(model: Any, x_test: Any, y_test: np.ndarray) -> dict[str, Any]:
    """Return standard binary-classification metrics for a fitted model."""
    predictions = model.predict(x_test)
    scores: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision": float(precision_score(y_test, predictions, zero_division=0)),
        "recall": float(recall_score(y_test, predictions, zero_division=0)),
        "f1": float(f1_score(y_test, predictions, zero_division=0)),
        "confusion_matrix": confusion_matrix(y_test, predictions).tolist(),
        "classification_report": classification_report(
            y_test,
            predictions,
            target_names=["Fake", "Real"],
            zero_division=0,
            output_dict=True,
        ),
    }

    if hasattr(model, "predict_proba"):
        probabilities = model.predict_proba(x_test)[:, 1]
    elif hasattr(model, "decision_function"):
        decision = model.decision_function(x_test)
        probabilities = 1 / (1 + np.exp(-decision))
    else:
        probabilities = None

    if probabilities is not None and len(set(y_test)) == 2:
        scores["roc_auc"] = float(roc_auc_score(y_test, probabilities))
        fpr, tpr, _ = roc_curve(y_test, probabilities)
        scores["roc_curve"] = {"fpr": fpr.tolist(), "tpr": tpr.tolist()}
    else:
        scores["roc_auc"] = None
        scores["roc_curve"] = None

    return scores
