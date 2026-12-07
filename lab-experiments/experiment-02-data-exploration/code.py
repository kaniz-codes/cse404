#!/usr/bin/env python
# coding: utf-8

# # Experiment 02: Understanding Datasets, Data Structures, Feature Types, and Data Exploration Techniques
# 
# ```
# Name: Kaniz Fatema
# ID: 20245103154
# Sec: 05
# Intake: 53
# ```
# Dataset: https://archive.ics.uci.edu/dataset/45/heart+disease

# # Step 1: Loading the Dataset

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

file_path = '/kaggle/input/datasets/kanizatema/heart-disease/processed.cleveland.data'

column_names = ['age', 'sex', 'cp', 'trestbps', 'chol', 'fbs', 'restecg',
                'thalach', 'exang', 'oldpeak', 'slope', 'ca', 'thal', 'target']

df = pd.read_csv(file_path, header=None, names=column_names)
df.head()


df.tail()


# # Step 2: Dataset Structure

print("Number of rows (samples)   :", df.shape[0])
print("Number of columns          :", df.shape[1])
print("Number of features         :", df.shape[1] - 1)
print("Target column              : target")
print("Total values in the dataset:", df.size)


df.info()


# # Step 3: Data Structures in Python for ML
# - **DataFrame** (pandas): a 2-D table with rows and named columns. The whole dataset is stored as a DataFrame.
# - **Series** (pandas): a single column with an index. One feature or the target is a Series.
# - **NumPy array**: a fast n-dimensional array of numbers. Models in scikit-learn work with arrays internally.

age_series = df['age']
print("Type of df           :", type(df))
print("Type of df['age']    :", type(age_series))
print("First 5 ages:\n", age_series.head())

data_array = df[['age', 'chol', 'thalach']].to_numpy()
print("\nType after to_numpy():", type(data_array))
print("Array shape          :", data_array.shape)
print("Array dimensions     :", data_array.ndim)
print("First 3 rows of the array:\n", data_array[:3])


# # Step 4: Feature Types
# | Feature | Meaning | Type |
# |---|---|---|
# | age | Age in years | Numerical (continuous) |
# | sex | 1 = male, 0 = female | Categorical (binary) |
# | cp | Chest pain type (1-4) | Categorical (nominal) |
# | trestbps | Resting blood pressure (mm Hg) | Numerical (continuous) |
# | chol | Serum cholesterol (mg/dl) | Numerical (continuous) |
# | fbs | Fasting blood sugar > 120 mg/dl | Categorical (binary) |
# | restecg | Resting ECG result (0-2) | Categorical (nominal) |
# | thalach | Maximum heart rate achieved | Numerical (continuous) |
# | exang | Exercise induced angina | Categorical (binary) |
# | oldpeak | ST depression from exercise | Numerical (continuous) |
# | slope | Slope of peak exercise ST segment (1-3) | Categorical (ordinal) |
# | ca | Number of major vessels (0-3) | Numerical (discrete) |
# | thal | 3 = normal, 6 = fixed defect, 7 = reversible defect | Categorical (nominal) |
# | target | Heart disease level (0-4) | Categorical (ordinal) - target |
# 
# All columns are stored as numbers, but many of them are really **categories**. The data type alone does not tell the feature type.

feature_types = {
    'Numerical (continuous)': ['age', 'trestbps', 'chol', 'thalach', 'oldpeak'],
    'Numerical (discrete)'  : ['ca'],
    'Categorical (binary)'  : ['sex', 'fbs', 'exang'],
    'Categorical (nominal)' : ['cp', 'restecg', 'thal'],
    'Categorical (ordinal)' : ['slope'],
}
for ftype, cols in feature_types.items():
    print(f"{ftype:24s}: {cols}")

print("\nNumber of unique values in each column:")
print(df.nunique())


# # Step 5: Checking Missing Values

print("Missing values found by isnull():")
print(df.isnull().sum().sum())

symbols = ['?', '-', '--', 'NA', 'N/A', 'null', 'None', '']
results = []
for symbol in symbols:
    for column in df.columns:
        count = (df[column].astype(str) == symbol).sum()
        if count > 0:
            results.append({'Column': column, 'Symbol': symbol, 'Count': count,
                            'Percentage': round(count / len(df) * 100, 2)})

print("\nHidden missing values (symbols):")
print(pd.DataFrame(results))


# Convert '?' to NaN and make ca and thal numeric for exploration
df = df.replace('?', np.nan)
df['ca'] = pd.to_numeric(df['ca'])
df['thal'] = pd.to_numeric(df['thal'])
print(df.isnull().sum()[df.isnull().sum() > 0])
print("\nData types after conversion:")
print(df.dtypes)


# # Step 6: Statistical Summary

num_cols = ['age', 'trestbps', 'chol', 'thalach', 'oldpeak']
df[num_cols].describe().round(2)


skewness = df[num_cols].skew().round(3)
print("Skewness of numerical features:")
print(skewness)


# # Step 7: Target Variable Distribution

target_counts = df['target'].value_counts().sort_index()
target_pct = (target_counts / len(df) * 100).round(2)
print(pd.DataFrame({'Count': target_counts, 'Percentage': target_pct}))

target_counts.plot(kind='bar', color='steelblue', edgecolor='black', figsize=(6, 4))
plt.title('Target Class Distribution')
plt.xlabel('Target (0 = no disease, 1-4 = disease level)')
plt.ylabel('Count')
plt.xticks(rotation=0)
plt.tight_layout()
plt.show()


# # Step 8: Distribution of Numerical Features (Histograms)

fig, axes = plt.subplots(2, 3, figsize=(14, 8))
for ax, col in zip(axes.ravel(), num_cols):
    sns.histplot(df[col], kde=True, ax=ax, color='teal')
    ax.set_title(f'Distribution of {col}')
axes.ravel()[-1].axis('off')
plt.tight_layout()
plt.show()


# # Step 9: Outlier Detection (Boxplots and IQR Method)

fig, axes = plt.subplots(1, 5, figsize=(16, 4))
for ax, col in zip(axes, num_cols):
    sns.boxplot(y=df[col], ax=ax, color='lightcoral')
    ax.set_title(col)
plt.tight_layout()
plt.show()


outlier_rows = []
for col in num_cols:
    Q1, Q3 = df[col].quantile(0.25), df[col].quantile(0.75)
    IQR = Q3 - Q1
    lower, upper = Q1 - 1.5 * IQR, Q3 + 1.5 * IQR
    n_out = ((df[col] < lower) | (df[col] > upper)).sum()
    outlier_rows.append({'Feature': col, 'Lower Limit': round(lower, 2),
                         'Upper Limit': round(upper, 2), 'Outliers': n_out})
pd.DataFrame(outlier_rows)


# # Step 10: Categorical Features (Count Plots)

cat_cols = ['sex', 'cp', 'fbs', 'restecg', 'exang', 'slope', 'ca', 'thal']
fig, axes = plt.subplots(2, 4, figsize=(16, 7))
for ax, col in zip(axes.ravel(), cat_cols):
    sns.countplot(x=df[col], ax=ax, color='mediumpurple')
    ax.set_title(f'Count of {col}')
plt.tight_layout()
plt.show()


# # Step 11: Correlation Analysis

corr = df.corr()
plt.figure(figsize=(11, 9))
sns.heatmap(corr, annot=True, fmt='.2f', cmap='coolwarm', vmin=-1, vmax=1)
plt.title('Correlation Heatmap')
plt.tight_layout()
plt.show()


print("Correlation of each feature with the target (sorted):")
print(corr['target'].drop('target').sort_values(ascending=False).round(3))


# # Step 12: Feature vs Target Relationship

df['disease'] = (df['target'] > 0).map({True: 'Disease', False: 'No Disease'})

print("Mean of numerical features for each group:")
print(df.groupby('disease')[num_cols].mean().round(2))


fig, axes = plt.subplots(1, 3, figsize=(15, 4))
sns.boxplot(x='disease', y='thalach', data=df, ax=axes[0], palette='Set2')
axes[0].set_title('Max Heart Rate vs Disease')
sns.boxplot(x='disease', y='oldpeak', data=df, ax=axes[1], palette='Set2')
axes[1].set_title('ST Depression (oldpeak) vs Disease')
sns.countplot(x='cp', hue='disease', data=df, ax=axes[2], palette='Set2')
axes[2].set_title('Chest Pain Type vs Disease')
plt.tight_layout()
plt.show()


# # Summary

print("Rows, Columns            :", df.shape[0], ",", len(column_names))
print("Numerical features       :", len(num_cols) + 1)
print("Categorical features     :", 7)
print("Missing values           : ca =", int(df['ca'].isnull().sum()), ", thal =", int(df['thal'].isnull().sum()))
print("Most common target class : 0 (", target_pct[0], "% )")
print("Strongest positive corr. : ", corr['target'].drop('target').idxmax(),
      round(corr['target'].drop('target').max(), 3))
print("Strongest negative corr. : ", corr['target'].drop('target').idxmin(),
      round(corr['target'].drop('target').min(), 3))

