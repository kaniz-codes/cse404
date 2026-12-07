#!/usr/bin/env python
# coding: utf-8

# # Experiment 03: Introduction to Regression and Classification Algorithms with Practical Implementation
# 
# ```
# Name: Kaniz Fatema
# ID: 20245103154
# Sec: 05
# Intake: 53
# ```
# Dataset: https://www.kaggle.com/datasets/mobeenfatimah/stroke-risk-prediction-dataset

# # Step 1: Loading the Dataset

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

file_path = '/kaggle/input/datasets/mobeenfatimah/stroke-risk-prediction-dataset/stroke_risk_prediction_dataset.csv'
df = pd.read_csv(file_path)

print("Shape:", df.shape)
df.head()


# # Step 2: Removing ID and Leakage Columns

# - `Patient_ID` is only an identifier, it has no medical meaning.
# - `AI_Health_Recommendation` and `Doctor_Consultation_Needed` are produced **after** the risk is known, so using them would leak the answer.
# - `Stroke_Risk_Score` and `Stroke_Risk` are the two targets. Each one is removed from the features of the other task, because the risk class is made directly from the score.

drop_cols = ['Patient_ID', 'AI_Health_Recommendation', 'Doctor_Consultation_Needed']
data = df.drop(columns=drop_cols)

print("Score range for each risk class:")
print(data.groupby('Stroke_Risk')['Stroke_Risk_Score'].agg(['min', 'max', 'count']))


# # Step 3: Missing Values and Feature Types

missing = data.isnull().sum()
missing = missing[missing > 0]
print(pd.DataFrame({'Missing': missing, 'Percentage': (missing / len(data) * 100).round(2)}))


features = data.drop(columns=['Stroke_Risk_Score', 'Stroke_Risk'])
num_cols = features.select_dtypes(include='number').columns.tolist()
cat_cols = features.select_dtypes(exclude='number').columns.tolist()
print("Numerical features  (", len(num_cols), "):", num_cols)
print("\nCategorical features (", len(cat_cols), "):", cat_cols)


# ## 3.1 Preprocessing Pipeline
# Numerical: fill missing with median, then scale. Categorical: fill missing with mode, then one-hot encode.
# The preprocessor is placed inside every model pipeline, so it learns only from the **training data**.

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

preprocessor = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler())]), num_cols),
    ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_cols),
])
print(preprocessor)


# # Part A: Regression
# **Target:** `Stroke_Risk_Score` (continuous). **Features:** all features except both targets.

# ## A.1 Train-Test Split

from sklearn.model_selection import train_test_split

X = features
y_reg = data['Stroke_Risk_Score']

Xr_train, Xr_test, yr_train, yr_test = train_test_split(X, y_reg, test_size=0.2, random_state=42)
print("X_train:", Xr_train.shape, " X_test:", Xr_test.shape)


# ## A.2 Train Regression Models

from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

reg_models = {
    'Linear Regression': LinearRegression(),
    'Decision Tree': DecisionTreeRegressor(max_depth=8, random_state=42),
    'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42, n_jobs=-1),
}

reg_rows, reg_preds = [], {}
for name, model in reg_models.items():
    pipe = Pipeline([('preprocess', preprocessor), ('model', model)])
    pipe.fit(Xr_train, yr_train)
    pred = pipe.predict(Xr_test)
    reg_preds[name] = pred
    reg_rows.append({
        'Model': name,
        'MAE': round(mean_absolute_error(yr_test, pred), 2),
        'MSE': round(mean_squared_error(yr_test, pred), 2),
        'RMSE': round(np.sqrt(mean_squared_error(yr_test, pred)), 2),
        'R2 Score': round(r2_score(yr_test, pred), 4),
    })

reg_results = pd.DataFrame(reg_rows)
reg_results


# ## A.3 Actual vs Predicted

fig, axes = plt.subplots(1, 3, figsize=(15, 4.5))
for ax, (name, pred) in zip(axes, reg_preds.items()):
    ax.scatter(yr_test[:1000], pred[:1000], alpha=0.4, s=12, color='teal')
    ax.plot([0, 100], [0, 100], 'r--', label='Perfect prediction')
    ax.set_title(name)
    ax.set_xlabel('Actual Stroke_Risk_Score')
    ax.set_ylabel('Predicted Stroke_Risk_Score')
    ax.legend()
plt.suptitle('Actual vs Predicted (first 1000 test samples)')
plt.tight_layout()
plt.show()


# # Part B: Classification
# **Target:** `Stroke_Risk` (Low, Moderate, High). **Features:** same features as Part A.

# ## B.1 Class Distribution and Stratified Split

y_clf = data['Stroke_Risk']
counts = y_clf.value_counts()
print(pd.DataFrame({'Count': counts, 'Percentage': (counts / len(y_clf) * 100).round(2)}))

Xc_train, Xc_test, yc_train, yc_test = train_test_split(
    X, y_clf, test_size=0.2, random_state=42, stratify=y_clf)
print("\nX_train:", Xc_train.shape, " X_test:", Xc_test.shape)


# ## B.2 Train Classification Models
# The classes are imbalanced, so precision, recall and F1 are reported as **macro averages** (every class counts equally).

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier
from sklearn.preprocessing import FunctionTransformer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             confusion_matrix, classification_report)

to_dense = FunctionTransformer(lambda m: m.toarray() if hasattr(m, 'toarray') else m)

clf_models = {
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': Pipeline([('dense', to_dense), ('nb', GaussianNB())]),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': Pipeline([('dense', to_dense),
                                   ('gb', HistGradientBoostingClassifier(random_state=42))]),
}

clf_rows, clf_pipes = [], {}
for name, model in clf_models.items():
    pipe = Pipeline([('preprocess', preprocessor), ('model', model)])
    pipe.fit(Xc_train, yc_train)
    pred = pipe.predict(Xc_test)
    clf_pipes[name] = pipe
    clf_rows.append({
        'Model': name,
        'Accuracy': round(accuracy_score(yc_test, pred), 4),
        'Precision': round(precision_score(yc_test, pred, average='macro'), 4),
        'Recall': round(recall_score(yc_test, pred, average='macro'), 4),
        'F1 Score': round(f1_score(yc_test, pred, average='macro'), 4),
    })

clf_results = pd.DataFrame(clf_rows).sort_values('F1 Score', ascending=False).reset_index(drop=True)
clf_results


# ## B.3 Best Classifier: Detailed Report

best_name = clf_results.iloc[0]['Model']
best_pipe = clf_pipes[best_name]
best_pred = best_pipe.predict(Xc_test)
labels = ['Low', 'Moderate', 'High']

print("Best classifier (by macro F1):", best_name)
print("\nClassification Report:\n", classification_report(yc_test, best_pred, labels=labels))

cm = confusion_matrix(yc_test, best_pred, labels=labels)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title(f'Confusion Matrix - {best_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()


# ## B.4 ROC Curves (One-vs-Rest) for the Best Classifier

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, roc_auc_score

proba = best_pipe.predict_proba(Xc_test)
classes = list(best_pipe.classes_)
Y_test = label_binarize(yc_test, classes=classes)

plt.figure(figsize=(6.5, 5.5))
for i, cls in enumerate(classes):
    fpr, tpr, _ = roc_curve(Y_test[:, i], proba[:, i])
    plt.plot(fpr, tpr, lw=2, label=f'{cls} (AUC = {roc_auc_score(Y_test[:, i], proba[:, i]):.3f})')
plt.plot([0, 1], [0, 1], 'k--', label='Random guess')
plt.xlabel('False Positive Rate')
plt.ylabel('True Positive Rate')
plt.title(f'ROC Curves - {best_name}')
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()

print("Macro ROC-AUC of all models:")
for name, pipe in clf_pipes.items():
    auc = roc_auc_score(yc_test, pipe.predict_proba(Xc_test), multi_class='ovr', average='macro')
    print(f"  {name:20s}: {auc:.4f}")


# ## B.5 Model Comparison

clf_results.set_index('Model')[['Accuracy', 'Precision', 'Recall', 'F1 Score']].plot(
    kind='bar', figsize=(11, 5), edgecolor='black', rot=15)
plt.ylim(0, 1)
plt.title('Classification Models Comparison')
plt.ylabel('Score')
plt.grid(axis='y', alpha=0.3)
plt.legend(loc='lower right')
plt.tight_layout()
plt.show()


# # Summary

best_reg = reg_results.sort_values('R2 Score', ascending=False).iloc[0]
print("Best regression model     :", best_reg['Model'],
      "| R2 =", best_reg['R2 Score'], "| RMSE =", best_reg['RMSE'])
print("Best classification model :", clf_results.iloc[0]['Model'],
      "| Accuracy =", clf_results.iloc[0]['Accuracy'],
      "| Macro F1 =", clf_results.iloc[0]['F1 Score'])

