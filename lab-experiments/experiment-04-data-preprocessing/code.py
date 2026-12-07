#!/usr/bin/env python
# coding: utf-8

# # Experiment 04: Implementation of Data Preprocessing Techniques: Missing Value Handling, Encoding, Feature Scaling, and Feature Selection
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


# # Step 2: Target-Feature Split and Leakage Removal
# - Target: `Stroke_Risk` (Low, Moderate, High).
# - `Patient_ID` is only an identifier.
# - `Stroke_Risk_Score` directly decides the target class, and `AI_Health_Recommendation` and `Doctor_Consultation_Needed` are produced after the risk is known. Keeping them would leak the answer, so they are removed.

leakage_cols = ['Patient_ID', 'Stroke_Risk_Score', 'AI_Health_Recommendation', 'Doctor_Consultation_Needed']

X = df.drop(columns=leakage_cols + ['Stroke_Risk'])
y = df['Stroke_Risk']

print("Feature shape:", X.shape)
print("Target shape :", y.shape)
print("\nTarget distribution:")
print(y.value_counts())


# # Step 3: Missing Value Handling

# ## 3.1 Find Missing Values (including symbols)

symbols = ['?', '-', '--', 'NA', 'N/A', 'null', 'None', '']
symbol_count = sum((X[col].astype(str) == s).sum() for col in X.columns for s in symbols)
print("Missing values written as symbols:", symbol_count)

missing = X.isnull().sum()
missing_summary = pd.DataFrame({
    'Missing Values': missing,
    'Missing Percentage': (missing / len(X) * 100).round(2)
})
missing_summary = missing_summary[missing_summary['Missing Values'] > 0].sort_values('Missing Values', ascending=False)
missing_summary


# ## 3.2 Drop Columns with More Than 20% Missing Values

columns_to_drop = missing_summary[missing_summary['Missing Percentage'] > 20].index.tolist()
print("Columns with more than 20% missing values:", columns_to_drop)
X = X.drop(columns=columns_to_drop)
print("Shape after dropping:", X.shape)


# ## 3.3 Train-Test Split (before imputation)
# The split is done **before** filling missing values, so the median and mode are learned from the training data only (no data leakage).

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("X_train:", X_train.shape, " X_test:", X_test.shape)


# ## 3.4 Imputation (median for numerical, mode for categorical)

from sklearn.impute import SimpleImputer

num_cols = X_train.select_dtypes(include='number').columns.tolist()
cat_cols = X_train.select_dtypes(exclude='number').columns.tolist()

num_imputer = SimpleImputer(strategy='median')
cat_imputer = SimpleImputer(strategy='most_frequent')

X_train_imp = X_train.copy()
X_test_imp = X_test.copy()
X_train_imp[num_cols] = num_imputer.fit_transform(X_train[num_cols])
X_test_imp[num_cols] = num_imputer.transform(X_test[num_cols])
X_train_imp[cat_cols] = cat_imputer.fit_transform(X_train[cat_cols])
X_test_imp[cat_cols] = cat_imputer.transform(X_test[cat_cols])

print("Missing values after imputation -> train:", X_train_imp.isnull().sum().sum(),
      "| test:", X_test_imp.isnull().sum().sum())


# # Step 4: Encoding Categorical Data
# - **Ordinal encoding** for categories with a natural order (e.g. Low < Moderate < High).
# - **Binary encoding** for Yes/No columns (No = 0, Yes = 1).
# - **One-hot encoding** for categories with no order (Gender, Country, Work_Type, Residence_Type).
# - **Label encoding** for the target.

ordinal_maps = {
    'Smoking_Status'         : {'Never': 0, 'Former': 1, 'Current': 2},
    'Alcohol_Consumption'    : {'Never': 0, 'Occasionally': 1, 'Frequently': 2},
    'Physical_Activity_Level': {'Low': 0, 'Moderate': 1, 'High': 2},
    'Stress_Level'           : {'Low': 0, 'Moderate': 1, 'High': 2},
    'Diet_Quality'           : {'Poor': 0, 'Average': 1, 'Healthy': 2},
    'Medication_Adherence'   : {'Poor': 0, 'Average': 1, 'Excellent': 2},
    'Air_Pollution_Exposure' : {'Low': 0, 'Medium': 1, 'High': 2},
}
binary_cols = ['Family_History_Stroke', 'Family_History_Heart_Disease', 'Diabetes', 'Hypertension',
               'Heart_Disease', 'Previous_TIA', 'Atrial_Fibrillation', 'Chronic_Kidney_Disease']
nominal_cols = ['Gender', 'Country', 'Work_Type', 'Residence_Type']

def encode(data):
    data = data.copy()
    for col, mapping in ordinal_maps.items():
        data[col] = data[col].map(mapping)
    for col in binary_cols:
        data[col] = data[col].map({'No': 0, 'Yes': 1})
    return data

X_train_enc = encode(X_train_imp)
X_test_enc = encode(X_test_imp)

# One-hot encoding (categories learned from training data)
X_train_enc = pd.get_dummies(X_train_enc, columns=nominal_cols, dtype=int)
X_test_enc = pd.get_dummies(X_test_enc, columns=nominal_cols, dtype=int)
X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)

print("Shape after encoding -> train:", X_train_enc.shape, "| test:", X_test_enc.shape)
print("Non-numeric columns left:", X_train_enc.select_dtypes(exclude='number').shape[1])
X_train_enc[['Smoking_Status', 'Stress_Level', 'Diabetes', 'Gender_Male', 'Residence_Type_Urban']].head()


from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
print("Target classes:", dict(zip(le.classes_, le.transform(le.classes_))))


# # Step 5: Feature Scaling

# ## 5.1 Effect of Scaling on Feature Values

from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler

sample_cols = ['Age', 'Blood_Glucose', 'Total_Cholesterol']
compare = {'Original': X_train_enc[sample_cols]}
for name, sc in {'Standard': StandardScaler(), 'MinMax': MinMaxScaler(), 'Robust': RobustScaler()}.items():
    compare[name] = pd.DataFrame(sc.fit_transform(X_train_enc[sample_cols]), columns=sample_cols)

for name, d in compare.items():
    print(f"--- {name} ---")
    print(d.describe().loc[['mean', 'std', 'min', 'max']].round(2), "\n")


# ## 5.2 Scaling Comparison: Models x Scaling Methods

from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score

models = {
    'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
}
scalers = {
    'No Scaling': None,
    'Standard': StandardScaler(),
    'MinMax': MinMaxScaler(),
    'Robust': RobustScaler(),
}

rows = []
for s_name, scaler in scalers.items():
    for m_name, model in models.items():
        steps = ([('scaler', scaler)] if scaler is not None else []) + [('model', model)]
        pipe = Pipeline(steps).fit(X_train_enc, y_train_enc)
        pred = pipe.predict(X_test_enc)
        rows.append({'Scaler': s_name, 'Model': m_name,
                     'Accuracy': accuracy_score(y_test_enc, pred),
                     'Macro F1': f1_score(y_test_enc, pred, average='macro')})

scaling_results = pd.DataFrame(rows)
acc_table = scaling_results.pivot(index='Model', columns='Scaler', values='Accuracy')[list(scalers)]
acc_table.round(4)


fig, ax = plt.subplots(figsize=(11, 5))
acc_table.plot(kind='bar', ax=ax, rot=0, edgecolor='black')
ax.set_ylim(0, 1)
ax.set_ylabel('Test Accuracy')
ax.set_title('Test Accuracy: Models x Scaling Methods')
ax.grid(axis='y', alpha=0.3)
ax.legend(title='Scaler', loc='lower right')
plt.tight_layout()
plt.show()


# # Step 6: Feature Selection

# ## 6.1 Correlation Filter (remove highly correlated features)

corr = X_train_enc[num_cols].corr().abs()
upper = corr.where(np.triu(np.ones(corr.shape), k=1).astype(bool))
high_pairs = upper.stack()
print("Feature pairs with correlation > 0.8:")
print(high_pairs[high_pairs > 0.8].round(3) if (high_pairs > 0.8).any() else "None")


# ## 6.2 Random Forest Feature Importance

rf = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
rf.fit(X_train_enc, y_train_enc)
importance = pd.Series(rf.feature_importances_, index=X_train_enc.columns).sort_values(ascending=False)

importance.head(15).sort_values().plot(kind='barh', figsize=(8, 6), color='seagreen', edgecolor='black')
plt.title('Top 15 Features (Random Forest Importance)')
plt.xlabel('Importance')
plt.tight_layout()
plt.show()


# ## 6.3 Recursive Feature Elimination with Cross-Validation (RFECV)
# RFECV removes the weakest feature step by step and keeps the number of features with the best cross-validation score.
# It uses only the **training data**.

from sklearn.feature_selection import RFECV
from sklearn.model_selection import StratifiedKFold

scaler = StandardScaler().fit(X_train_enc)
X_train_sc = pd.DataFrame(scaler.transform(X_train_enc), columns=X_train_enc.columns)
X_test_sc = pd.DataFrame(scaler.transform(X_test_enc), columns=X_train_enc.columns)

selector = RFECV(
    estimator=LogisticRegression(max_iter=2000, random_state=42),
    step=2,
    cv=StratifiedKFold(n_splits=3, shuffle=True, random_state=42),
    scoring='accuracy',
    min_features_to_select=5,
    n_jobs=-1,
)
selector.fit(X_train_sc, y_train_enc)

selected_features = X_train_enc.columns[selector.support_].tolist()
print("Features before selection:", X_train_enc.shape[1])
print("Features after selection :", len(selected_features))
print("\nSelected features:", selected_features)


n_feats = selector.cv_results_['n_features']
scores = selector.cv_results_['mean_test_score']
plt.figure(figsize=(8, 4))
plt.plot(n_feats, scores, marker='o')
plt.axvline(len(selected_features), color='red', linestyle='--', label=f'Selected = {len(selected_features)}')
plt.xlabel('Number of features')
plt.ylabel('CV accuracy')
plt.title('RFECV: CV Accuracy vs Number of Features')
plt.legend()
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()


# ## 6.4 Models with All Features vs Selected Features

rows = []
for m_name, model in models.items():
    for label, cols in [('All features', X_train_sc.columns), ('Selected features', selected_features)]:
        model.fit(X_train_sc[cols], y_train_enc)
        pred = model.predict(X_test_sc[cols])
        rows.append({'Model': m_name, 'Features': label, 'No. of Features': len(cols),
                     'Accuracy': round(accuracy_score(y_test_enc, pred), 4),
                     'Macro F1': round(f1_score(y_test_enc, pred, average='macro'), 4)})

fs_results = pd.DataFrame(rows)
fs_results


# # Step 7: Before vs After Preprocessing
# **Before:** only the raw numerical columns, missing values filled with the mean, no encoding, no scaling.
# **After:** imputation + encoding + scaling + feature selection.

from sklearn.metrics import classification_report

raw_num = X.select_dtypes(include='number').columns
before_imp = SimpleImputer(strategy='mean').fit(X_train[raw_num])
Xb_train = before_imp.transform(X_train[raw_num])
Xb_test = before_imp.transform(X_test[raw_num])

rows = []
for m_name, model in models.items():
    model.fit(Xb_train, y_train_enc)
    before_acc = accuracy_score(y_test_enc, model.predict(Xb_test))
    after_acc = fs_results[(fs_results['Model'] == m_name) &
                           (fs_results['Features'] == 'Selected features')]['Accuracy'].values[0]
    rows.append({'Model': m_name, 'Before Preprocessing': round(before_acc, 4),
                 'After Preprocessing': after_acc, 'Improvement': round(after_acc - before_acc, 4)})

before_after = pd.DataFrame(rows)
print(before_after.to_string(index=False))

before_after.set_index('Model')[['Before Preprocessing', 'After Preprocessing']].plot(
    kind='bar', figsize=(9, 4.5), rot=0, edgecolor='black', color=['grey', 'seagreen'])
plt.ylim(0, 1)
plt.ylabel('Test Accuracy')
plt.title('Accuracy Before and After Preprocessing')
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# ## 7.1 Best Model: Classification Report

best = before_after.sort_values('After Preprocessing', ascending=False).iloc[0]['Model']
best_model = models[best].fit(X_train_sc[selected_features], y_train_enc)
best_pred = best_model.predict(X_test_sc[selected_features])
print("Best model after preprocessing:", best)
print("\n", classification_report(y_test_enc, best_pred, target_names=le.classes_))

