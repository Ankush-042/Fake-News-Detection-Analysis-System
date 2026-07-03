"""Train, evaluate, and persist the best fake-news classifier."""

from __future__ import annotations

import logging
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from config import CV_FOLDS, DATASET_PATH, METRICS_PATH, MODEL_DIR, MODEL_PATH, RANDOM_STATE, TEST_SIZE, TFIDF_CONFIG, VECTORIZER_PATH
from utils.evaluation import get_scores
from utils.preprocessing import load_dataset

logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
LOGGER = logging.getLogger(__name__)


def model_candidates() -> dict[str, tuple[Pipeline, dict[str, list[Any]]]]:
    """Create candidate pipelines and search grids."""
    base_vectorizer = TfidfVectorizer(**TFIDF_CONFIG)
    return {
        "Logistic Regression": (
            Pipeline([
                ("tfidf", base_vectorizer),
                ("model", LogisticRegression(max_iter=1500, class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            {
                "tfidf__max_features": [8000, 12000],
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "model__C": [0.7, 1.0, 1.5],
            },
        ),
        "Multinomial Naive Bayes": (
            Pipeline([
                ("tfidf", base_vectorizer),
                ("model", MultinomialNB()),
            ]),
            {
                "tfidf__max_features": [8000, 12000],
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "model__alpha": [0.4, 0.7, 1.0],
            },
        ),
        "Linear SVM": (
            Pipeline([
                ("tfidf", base_vectorizer),
                ("model", LinearSVC(class_weight="balanced", random_state=RANDOM_STATE)),
            ]),
            {
                "tfidf__max_features": [8000, 12000],
                "tfidf__ngram_range": [(1, 1), (1, 2)],
                "model__C": [0.5, 1.0, 1.5],
            },
        ),
    }


def train(dataset_path: Path = DATASET_PATH) -> dict[str, Any]:
    """Train all candidate models and save the best-performing pipeline."""
    df = load_dataset(str(dataset_path))
    x_train, x_test, y_train, y_test = train_test_split(
        df["clean_text"],
        df["target"],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=df["target"],
    )

    cv = StratifiedKFold(n_splits=CV_FOLDS, shuffle=True, random_state=RANDOM_STATE)
    results: list[dict[str, Any]] = []
    best_search: GridSearchCV | None = None
    best_score = -1.0

    for name, (pipeline, params) in model_candidates().items():
        LOGGER.info("Training %s", name)
        search = GridSearchCV(
            pipeline,
            params,
            scoring="f1",
            cv=cv,
            n_jobs=-1,
            error_score="raise",
        )
        search.fit(x_train, y_train)
        scores = get_scores(search.best_estimator_, x_test, y_test.to_numpy())
        cv_scores = cross_val_score(search.best_estimator_, x_train, y_train, scoring="f1", cv=cv, n_jobs=-1)
        result = {
            "model_name": name,
            "best_params": search.best_params_,
            "cv_f1_mean": float(cv_scores.mean()),
            "cv_f1_std": float(cv_scores.std()),
            **scores,
        }
        results.append(result)

        ranking_score = (scores["f1"] * 0.7) + (result["cv_f1_mean"] * 0.3)
        if ranking_score > best_score:
            best_score = ranking_score
            best_search = search

    if best_search is None:
        raise RuntimeError("No model completed training.")

    best_pipeline = best_search.best_estimator_
    best_name = next(result["model_name"] for result in results if result["best_params"] == best_search.best_params_)
    best_metrics = next(result for result in results if result["model_name"] == best_name)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipeline, MODEL_PATH)
    joblib.dump(best_pipeline.named_steps["tfidf"], VECTORIZER_PATH)

    metrics = {
        "best_model": best_name,
        "dataset_rows": int(len(df)),
        "train_rows": int(len(x_train)),
        "test_rows": int(len(x_test)),
        "model_results": results,
        "best_metrics": best_metrics,
    }
    joblib.dump(metrics, METRICS_PATH)

    LOGGER.info("Saved best model: %s", best_name)
    return metrics


if __name__ == "__main__":
    output = train()
    print(pd.DataFrame(output["model_results"])[["model_name", "accuracy", "precision", "recall", "f1", "cv_f1_mean"]])
    print(f"Best model: {output['best_model']}")
