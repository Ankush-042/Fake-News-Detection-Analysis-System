"""Project configuration for the fake news detection application."""

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_DIR = BASE_DIR / "models"
ASSETS_DIR = BASE_DIR / "assets"

DATASET_PATH = DATA_DIR / "news_dataset.csv"
MODEL_PATH = MODEL_DIR / "best_model.joblib"
VECTORIZER_PATH = MODEL_DIR / "tfidf_vectorizer.joblib"
METRICS_PATH = MODEL_DIR / "metrics.joblib"

RANDOM_STATE = 42
TEST_SIZE = 0.25
CV_FOLDS = 3

LABELS = {0: "Fake", 1: "Real"}
REVERSE_LABELS = {"fake": 0, "real": 1}

TFIDF_CONFIG = {
    "max_features": 12000,
    "ngram_range": (1, 2),
    "min_df": 2,
    "max_df": 0.92,
    "sublinear_tf": True,
}
