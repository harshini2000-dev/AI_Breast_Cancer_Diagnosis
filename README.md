# Breast Cancer Classification + RAG Assistant

Student project for learning only. Not a medical tool.

## What it does
- Classifies samples as benign or malignant from 30 cell-nucleus measurements
- Answers questions from PDF guides, showing the retrieved passages (Sentence Transformers, FAISS, Gemini)

## Data
Breast Cancer Wisconsin (Diagnostic), 569 records (UCI), exported from scikit-learn to `data.csv`.

## Results
Logistic Regression, stratified 80/20 split, scaling fitted on training data only.

| Metric | 5-fold CV (train) | Test (114 records) |
|---|---|---|
| Accuracy | 0.974 | 0.965 |
| Recall (malignant) | 0.953 | 0.929 |
| ROC-AUC | 0.996 | 0.996 |

## Run
1. `pip install -r requirements.txt`
2. Put public breast cancer guide PDFs in `docs/`
3. Put `GEMINI_API_KEY = "your-key"` in `.streamlit/secrets.toml` (never commit this file)
4. `streamlit run app.py`
