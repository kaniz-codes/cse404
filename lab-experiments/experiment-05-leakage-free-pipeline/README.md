# Lab Experiment 05: Design and Implementation of a Leakage-Free Machine Learning Pipeline with Cross-Validation and Model Evaluation

## Files

| File | Description |
|------|-------------|
| `code.ipynb` | Kaggle notebook with code and output |
| `code.py` | Python code file (same code as the notebook) |
| `code-and-output.pdf` | Printable PDF of the code and output |

## Dataset

Stroke Risk Prediction (Kaggle) — https://www.kaggle.com/datasets/mobeenfatimah/stroke-risk-prediction-dataset

## Work Done

- Detected and removed leakage columns
- Built a pipeline so preprocessing is fitted only on training folds
- Evaluated 6 models with stratified 5-fold cross-validation
- Tuned Gradient Boosting with GridSearchCV and built a soft-voting ensemble
- Tested once on the untouched test set and checked overfitting

## Code

- [Open Notebook](code.ipynb)
- [Open Python Code](code.py)
