@echo off
setlocal

cd /d "%~dp0"

if not exist ".venv\Scripts\python.exe" (
    python -m venv .venv
)

set PYTHONIOENCODING=utf-8
set PIP_PROGRESS_BAR=off

".venv\Scripts\python.exe" -m pip install --progress-bar off -r requirements.txt

if not exist "models\best_model.joblib" (
    ".venv\Scripts\python.exe" train.py
)

".venv\Scripts\python.exe" -m streamlit run app.py
