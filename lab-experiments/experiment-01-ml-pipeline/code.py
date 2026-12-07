#!/usr/bin/env python
# coding: utf-8

# # Experiment 01: Introduction to the Basic End-to-End Machine Learning Pipeline
# 
# ```
# Name: Kaniz Fatema
# ID: 20245103154
# Sec: 05
# Intake: 53
# ```
# Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease

# ## Problem Statement
# Predict the level of heart disease of a patient (target = 0, 1, 2, 3, 4) from 13 clinical features.
# This is a **multiclass classification** problem.
# 
# **Pipeline steps:** Data Loading -> Exploration -> Data Preparation -> Train-Test Split -> Model Training -> Evaluation -> Full Pipeline -> Improving Accuracy -> Save Model and Predict New Data

# # Step 1: Data Loading and Exploration

import warnings
warnings.filterwarnings('ignore')

import pandas as pd

file_path = '/kaggle/input/datasets/kanizatema/heart-disease/processed.cleveland.data'

column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg', 
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

df = pd.read_csv(file_path, header=None, names=column_names)

df.head()


df.info()


df.describe().round(2)


# ## 1.1 Target Class Distribution

import matplotlib.pyplot as plt

class_counts = df['target'].value_counts().sort_index()
print(class_counts)

class_counts.plot(kind='bar', color='steelblue', edgecolor='black', figsize=(6, 4))
plt.title('Number of Patients in Each Target Class')
plt.xlabel('Target (0 = no disease, 1-4 = disease level)')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# # Step 2: Data Preparation

# ## 2.1 Target-Feature Split

target_column = ['target']

X = df.drop(columns=target_column)
y = df['target']

print("Feature shape:", X.shape)
print("Target shape:", y.shape)


# ## 2.2 Find if there's missing value

X.isnull().sum()


# ## 2.3 Find if there's missing value including symbols

symbols = ['?', '-', '--', 'NA', 'N/A', 'null', 'None', '']

results = []

for symbol in symbols:
    for column in X.columns:
        count = (X[column] == symbol).sum()

        if count > 0:
            percentage = (count / len(X)) * 100

            results.append({
                'Column': column,
                'Symbol': symbol,
                'Count': count,
                'Percentage': round(percentage, 2)
            })

symbol_summary = pd.DataFrame(results)

symbol_summary


# Drop threshold > 20%. Both columns are below 20%, so they are imputed instead of dropped.

# ## 2.4 Imputation

import numpy as np

X_clean = X.copy()
X_clean.replace('?', np.nan, inplace=True)

numeric_cols = X_clean.select_dtypes(include=['int64', 'float64']).columns
categorical_cols = X_clean.select_dtypes(include=['object']).columns

for col in numeric_cols:
    X_clean[col] = X_clean[col].fillna(X_clean[col].median())

for col in categorical_cols:
    mode_value = X_clean[col].mode()
    if not mode_value.empty:
        X_clean[col] = X_clean[col].fillna(mode_value[0])

X_clean['ca'] = pd.to_numeric(X_clean['ca'])
X_clean['thal'] = pd.to_numeric(X_clean['thal'])

print(X_clean.isnull().sum().sum())
print(X_clean.dtypes)


# ## 2.5 Check Imputation

missing_summary = pd.DataFrame({
    'Missing Values': X_clean.isnull().sum(),
    'Missing Percentage': (
        X_clean.isnull().sum() / len(X_clean) * 100
    ).round(2)
})

missing_summary


# ## 2.6 Label Encoding

import numpy as np
from sklearn.preprocessing import LabelEncoder

X_clean = X_clean.replace('?', np.nan)

for col in X_clean.columns:
    if X_clean[col].dtype == 'object':
        X_clean[col] = X_clean[col].astype(str)
        le = LabelEncoder()
        X_clean[col] = le.fit_transform(X_clean[col])

print(X_clean.info())


# # Step 3: Train-Test Split

from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X_clean, y, test_size=0.2, random_state=42)

print("X_train shape:", X_train.shape)
print("X_test shape:", X_test.shape)
print("y_train shape:", y_train.shape)
print("y_test shape:", y_test.shape)


# # Step 4: Model Training and Evaluation (Gaussian Naive Bayes)

from sklearn.naive_bayes import GaussianNB
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

nb_model = GaussianNB()
nb_model.fit(X_train, y_train)

y_pred = nb_model.predict(X_test)

print("Accuracy Score:", accuracy_score(y_test, y_pred))
print("\nConfusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))


# ## 4.1 Confusion Matrix Visualization

import seaborn as sns

cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(6, 5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
            xticklabels=nb_model.classes_, yticklabels=nb_model.classes_)
plt.title('Confusion Matrix - Gaussian Naive Bayes')
plt.xlabel('Predicted Class')
plt.ylabel('Actual Class')
plt.tight_layout()
plt.show()


# # Step 5: Complete End-to-End Pipeline using scikit-learn `Pipeline`
# All steps (imputation + model) are joined into one object.
# The imputer learns its values from the **training data only**, then the same values are used on the test data.

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer

# Raw features: replace '?' with NaN and convert every column to numbers
X_raw = X.replace('?', np.nan).apply(pd.to_numeric)

Xr_train, Xr_test, yr_train, yr_test = train_test_split(X_raw, y, test_size=0.2, random_state=42)

cat_cols = ['ca', 'thal']
num_cols = [c for c in X_raw.columns if c not in cat_cols]

preprocessor = ColumnTransformer([
    ('num', SimpleImputer(strategy='median'), num_cols),
    ('cat', SimpleImputer(strategy='most_frequent'), cat_cols),
])

full_pipeline = Pipeline([
    ('preprocess', preprocessor),
    ('model', GaussianNB()),
])

full_pipeline.fit(Xr_train, yr_train)
yr_pred = full_pipeline.predict(Xr_test)

print("Pipeline Test Accuracy:", round(accuracy_score(yr_test, yr_pred), 4))
print(full_pipeline)


# # Step 6: Improving Accuracy
# **Why is the accuracy low (49.18%)?**
# 
# 1. The target has **5 classes** but only 303 rows, and the classes are **imbalanced** (class 4 has only 13 patients).
# 2. Disease levels 1-4 have very similar feature values, so they are hard to separate.
# 3. Gaussian Naive Bayes assumes every feature is independent and normally distributed, but many features here are categorical.
# 4. The split was not stratified, so small classes may be badly represented in the test set.
# 
# **What we try:**
# 
# - 6.1 Stratified split + better models on the same 5-class problem.
# - 6.2 Convert the target to **binary** (0 = no disease, 1 = disease). The UCI dataset description notes that most studies on this dataset focus on presence (1-4) vs absence (0) of disease.
# - Models are compared with **5-fold stratified cross-validation** on the training data, which is more reliable than one test score.

# ## 6.1 Better Models on the 5-Class Problem (Stratified Split)

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import StratifiedKFold, cross_val_score

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

models = {
    'Naive Bayes': GaussianNB(),
    'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=200, random_state=42),
}

Xm_train, Xm_test, ym_train, ym_test = train_test_split(
    X_raw, y, test_size=0.2, random_state=42, stratify=y)

rows = []
for name, model in models.items():
    pipe = Pipeline([('impute', SimpleImputer(strategy='most_frequent')), ('model', model)])
    cv_acc = cross_val_score(pipe, Xm_train, ym_train, cv=cv, scoring='accuracy').mean()
    pipe.fit(Xm_train, ym_train)
    test_acc = accuracy_score(ym_test, pipe.predict(Xm_test))
    rows.append({'Model': name, 'CV Accuracy': round(cv_acc, 4), 'Test Accuracy': round(test_acc, 4)})

multi_results = pd.DataFrame(rows)
multi_results


# ## 6.2 Binary Target: Presence vs Absence of Heart Disease

from sklearn.preprocessing import StandardScaler, OneHotEncoder

# 0 = no disease, 1 = disease (original classes 1, 2, 3, 4)
y_binary = (y > 0).astype(int)
print("Binary class counts:")
print(y_binary.value_counts().sort_index())

Xb_train, Xb_test, yb_train, yb_test = train_test_split(
    X_raw, y_binary, test_size=0.2, random_state=42, stratify=y_binary)

# Numeric features: fill with median, then scale
# Categorical features: fill with mode, then one-hot encode
num_features = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak', 'ca']
cat_features = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'thal']

better_preprocessor = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler())]), num_features),
    ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat_features),
])

rows = []
for name, model in models.items():
    pipe = Pipeline([('preprocess', better_preprocessor), ('model', model)])
    cv_acc = cross_val_score(pipe, Xb_train, yb_train, cv=cv, scoring='accuracy').mean()
    pipe.fit(Xb_train, yb_train)
    test_acc = accuracy_score(yb_test, pipe.predict(Xb_test))
    rows.append({'Model': name, 'CV Accuracy': round(cv_acc, 4), 'Test Accuracy': round(test_acc, 4)})

binary_results = pd.DataFrame(rows)
binary_results


# ## 6.3 Final Model (best CV accuracy) and its Evaluation

best_name = binary_results.sort_values('CV Accuracy', ascending=False).iloc[0]['Model']
print("Best model by CV accuracy:", best_name)

final_pipeline = Pipeline([('preprocess', better_preprocessor), ('model', models[best_name])])
final_pipeline.fit(Xb_train, yb_train)
yb_pred = final_pipeline.predict(Xb_test)

print("\nTest Accuracy:", round(accuracy_score(yb_test, yb_pred), 4))
print("\nClassification Report:\n",
      classification_report(yb_test, yb_pred, target_names=['No Disease', 'Disease']))

cm_b = confusion_matrix(yb_test, yb_pred)
plt.figure(figsize=(5, 4))
sns.heatmap(cm_b, annot=True, fmt='d', cmap='Greens',
            xticklabels=['No Disease', 'Disease'], yticklabels=['No Disease', 'Disease'])
plt.title(f'Confusion Matrix - {best_name} (Binary)')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()


# ## 6.4 Accuracy Comparison

comparison = pd.DataFrame({
    'Setup': ['Baseline: Naive Bayes, 5 classes',
              'Best model, 5 classes (stratified)',
              f'Final: {best_name}, binary'],
    'Test Accuracy': [round(accuracy_score(y_test, y_pred), 4),
                      multi_results['Test Accuracy'].max(),
                      round(accuracy_score(yb_test, yb_pred), 4)],
})
print(comparison.to_string(index=False))

plt.figure(figsize=(7, 4))
plt.barh(comparison['Setup'], comparison['Test Accuracy'], color=['grey', 'steelblue', 'green'])
for i, v in enumerate(comparison['Test Accuracy']):
    plt.text(v + 0.01, i, f'{v:.2%}', va='center')
plt.xlim(0, 1)
plt.xlabel('Test Accuracy')
plt.title('Accuracy Before and After Improvement')
plt.tight_layout()
plt.show()


# # Step 7: Save the Final Model and Predict on New Data

import joblib

joblib.dump(final_pipeline, 'heart_disease_model.pkl')
print("Model saved as heart_disease_model.pkl")

loaded_model = joblib.load('heart_disease_model.pkl')

# A new patient (same feature columns as the training data)
new_patient = pd.DataFrame([{
    'age': 58, 'sex': 1, 'cp': 4, 'trestbps': 140, 'chol': 260,
    'fbs': 0, 'restecg': 2, 'thalach': 130, 'exang': 1,
    'oldpeak': 2.0, 'slope': 2, 'ca': 1, 'thal': 7
}])

pred = loaded_model.predict(new_patient)[0]
prob = loaded_model.predict_proba(new_patient)[0]

print("\nPrediction:", "Disease" if pred == 1 else "No Disease")
print(f"Probability of No Disease: {prob[0]:.4f}")
print(f"Probability of Disease   : {prob[1]:.4f}")

