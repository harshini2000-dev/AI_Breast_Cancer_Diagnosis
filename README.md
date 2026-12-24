# Breast Cancer Classification and Information (RAG) Assistant

A Streamlit app that combines a machine learning classifier with a retrieval-augmented (RAG) question-answering assistant.

**Live demo:** <https://ai-breast-cancer-diagnosis-rag.streamlit.app/>

> For research and learning only. This is not a medical diagnosis tool.

## Features
- **Check a patient:** pick a held-out record, see the model's prediction and probability, and compare it with the recorded diagnosis
- **Explainability:** all 30 measurements with plain-English meanings, and a chart of the features the model relies on most
- **Ask a question:** answers from breast cancer guide PDFs, with the source listed at the end
- Backup Gemini models if one is busy or unavailable

## How it works
**Classifier:** `StandardScaler` + Logistic Regression in one scikit-learn pipeline, so scaling is learned from training data only.

**RAG:** PDF text → overlapping chunks → Sentence Transformers (`all-MiniLM-L6-v2`) embeddings → FAISS search → Gemini answers using only the retrieved text.

## Data
[Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast-cancer-wisconsin-diagnostic): 569 records with 30 measurements of cell nuclei, exported from scikit-learn to `data.csv`.

## Results
Stratified 80/20 split. Logistic Regression was compared with SVM and Random Forest using 5-fold cross-validation on the training set.

| Metric | 5-fold CV (train) | Test (114 records) |
|---|---|---|
| Accuracy | 97.4% | 96.5% |
| Recall (malignant) | 95.3% | 92.9% |
| ROC-AUC | 0.996 | 0.996 |

The model missed 3 of 42 malignant cases in the test set.

## Run locally
```bash
pip install -r requirements.txt
```
1. Put breast cancer guide PDFs in a `docs/` folder
2. Create a `.env` file containing `GEMINI_API_KEY=your-key` (never commit it)
3. Start the app:
```bash
streamlit run app.py
```
To reproduce the scores, run `python model.py`.

## Project structure
| File | Purpose |
|---|---|
| `app.py` | Streamlit interface |
| `model.py` | Data split, model comparison and evaluation |
| `rag.py` | Indexing, retrieval and answer generation |
| `data.csv` | Dataset |

## Limitations
- Small, well-separated research dataset; not validated on other hospitals or patients
- The app takes stored records, not new images
- RAG answers depend on the PDFs provided and have not been formally evaluated
