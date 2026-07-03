# Fake News Detection & Analysis System

A complete Streamlit machine-learning application that classifies news text as **Real** or **Fake** using NLP preprocessing, TF-IDF feature extraction, model comparison, evaluation, persisted artifacts, and an interactive dashboard.

## Features

- Streamlit web interface with Home, News Detection, Dataset Insights, Model Performance, and About pages.
- Text cleaning, normalization, tokenization, stop-word removal, and lightweight lemmatization.
- TF-IDF feature extraction inside scikit-learn pipelines to avoid data leakage.
- Model comparison across Logistic Regression, Multinomial Naive Bayes, and Linear SVM.
- GridSearchCV hyperparameter tuning and stratified cross-validation.
- Accuracy, precision, recall, F1, ROC-AUC, confusion matrix, and classification report.
- Saved model artifacts with Joblib.
- Input validation and clear error handling for weak or invalid text.

## Project Structure

```text
Fake News Detection & Analysis System/
├── app.py
├── train.py
├── predict.py
├── config.py
├── requirements.txt
├── README.md
├── data/
│   └── news_dataset.csv
├── models/
├── utils/
│   ├── preprocessing.py
│   ├── evaluation.py
│   └── visualization.py
├── pages/
│   ├── 1_News_Detection.py
│   ├── 2_Dataset_Insights.py
│   ├── 3_Model_Performance.py
│   └── 4_About.py
└── tests/
    └── test_core.py
```

## Setup

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python train.py
streamlit run app.py
```

On Windows, you can also double-click `run_app.bat` or run:

```bash
run_app.bat
```

## Dataset

The repository includes a compact labeled dataset in `data/news_dataset.csv` so the app can train and run immediately after dependencies are installed. For a portfolio deployment, you can replace or merge this file with a larger public dataset such as ISOT, WELFake, or Kaggle Fake and Real News. Keep the required columns:

- `title`
- `text`
- `label` with values `real` or `fake`

After changing the dataset, run:

```bash
python train.py
```

## Training

`train.py` loads and validates the dataset, cleans text, splits data before TF-IDF fitting, trains three candidate models using GridSearchCV, evaluates them on a held-out test split, selects the best model by F1-oriented ranking, and saves:

- `models/best_model.joblib`
- `models/tfidf_vectorizer.joblib`
- `models/metrics.joblib`

## Running Tests

```bash
python -m pytest
```

## Deployment

For Streamlit Community Cloud, Render, or Hugging Face Spaces:

1. Push the project folder to a repository.
2. Make sure `requirements.txt` is included.
3. Train locally and include the `models/` artifacts, or configure the platform to run `python train.py` before launch.
4. Set the app command to:

```bash
streamlit run app.py
```

## Future Improvements

- Train on a larger verified dataset such as ISOT or WELFake.
- Add transformer embeddings for semantic classification.
- Calibrate Linear SVM confidence scores.
- Add article source credibility signals.
- Add drift monitoring and scheduled retraining.

## License

This project is prepared for educational and portfolio use.
