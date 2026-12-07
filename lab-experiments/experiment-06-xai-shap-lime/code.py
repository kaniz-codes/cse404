#!/usr/bin/env python
# coding: utf-8

# # Experiment 06: Introduction to Explainable Artificial Intelligence (XAI): Model Interpretability Using SHAP and LIME
# 
# ```
# Name: Kaniz Fatema
# ID: 20245103154
# Sec: 05
# Intake: 53
# ```
# Dataset: https://www.kaggle.com/datasets/mobeenfatimah/stroke-risk-prediction-dataset

# # Step 1: Installing and Importing Libraries

# Run this in a terminal first if lime is not installed:
# pip install lime

import warnings
warnings.filterwarnings('ignore')

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import lime
import lime.lime_tabular

print("SHAP version:", shap.__version__)


# # Step 2: Loading the Dataset and Removing Leakage

file_path = '/kaggle/input/datasets/mobeenfatimah/stroke-risk-prediction-dataset/stroke_risk_prediction_dataset.csv'
df = pd.read_csv(file_path)

leakage_cols = ['Patient_ID', 'Stroke_Risk_Score', 'AI_Health_Recommendation', 'Doctor_Consultation_Needed']
X = df.drop(columns=leakage_cols + ['Stroke_Risk'])
y = df['Stroke_Risk']

print("Shape:", X.shape)
print("\nTarget distribution:")
print(y.value_counts())


# # Step 3: Train-Test Split and Preprocessing

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

num_cols = X_train.select_dtypes(include='number').columns.tolist()
cat_cols = X_train.select_dtypes(exclude='number').columns.tolist()

# Imputation (fitted on training data only)
num_imp = SimpleImputer(strategy='median').fit(X_train[num_cols])
cat_imp = SimpleImputer(strategy='most_frequent').fit(X_train[cat_cols])
for data in (X_train, X_test):
    data[num_cols] = num_imp.transform(data[num_cols])
    data[cat_cols] = cat_imp.transform(data[cat_cols])

print("Missing values left -> train:", X_train.isnull().sum().sum(), "| test:", X_test.isnull().sum().sum())


# Encoding: keep feature names readable so the explanations are easy to understand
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

X_train_enc = pd.get_dummies(encode(X_train), columns=nominal_cols, dtype=int)
X_test_enc = pd.get_dummies(encode(X_test), columns=nominal_cols, dtype=int)
X_test_enc = X_test_enc.reindex(columns=X_train_enc.columns, fill_value=0)
X_train_enc = X_train_enc.astype(float)
X_test_enc = X_test_enc.astype(float)

from sklearn.preprocessing import LabelEncoder
le = LabelEncoder()
y_train_enc = le.fit_transform(y_train)
y_test_enc = le.transform(y_test)
class_names = list(le.classes_)

print("Encoded shape -> train:", X_train_enc.shape, "| test:", X_test_enc.shape)
print("Classes:", dict(enumerate(class_names)))


# # Step 4: Training the Model to Explain (XGBoost)
# A tree-based gradient boosting model gives good accuracy, but it is a **black box**: we cannot easily see why it makes a prediction.
# SHAP and LIME will be used to explain it.

from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, classification_report, confusion_matrix

model = XGBClassifier(n_estimators=300, learning_rate=0.1, max_depth=5,
                      eval_metric='mlogloss', random_state=42, n_jobs=-1)
model.fit(X_train_enc, y_train_enc)
y_pred = model.predict(X_test_enc)

print("Accuracy :", round(accuracy_score(y_test_enc, y_pred), 4))
print("Precision:", round(precision_score(y_test_enc, y_pred, average='macro'), 4))
print("Recall   :", round(recall_score(y_test_enc, y_pred, average='macro'), 4))
print("F1 Score :", round(f1_score(y_test_enc, y_pred, average='macro'), 4))
print("\nClassification Report:\n", classification_report(y_test_enc, y_pred, target_names=class_names))


cm = confusion_matrix(y_test_enc, y_pred)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=class_names, yticklabels=class_names)
plt.title('Confusion Matrix - XGBoost')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()


# # Step 5: SHAP (SHapley Additive exPlanations)
# SHAP gives every feature a **contribution value** for each prediction.
# A positive SHAP value pushes the prediction **towards** a class; a negative value pushes it **away**.
# `TreeExplainer` computes exact SHAP values for tree models. We use 1000 test patients to keep it fast.

X_explain = X_test_enc.sample(1000, random_state=42)

explainer = shap.TreeExplainer(model)
shap_exp = explainer(X_explain)          # shape: (patients, features, classes)
print("SHAP values shape:", shap_exp.values.shape)

high_idx = class_names.index('High')
low_idx = class_names.index('Low')


# ## 5.1 Global Feature Importance (mean |SHAP|)

mean_abs = pd.DataFrame(np.abs(shap_exp.values).mean(axis=0),
                        index=X_explain.columns, columns=class_names)
mean_abs['Overall'] = mean_abs.sum(axis=1)
top10 = mean_abs.sort_values('Overall', ascending=False).head(10)
print(top10.round(4))

top10[class_names].sort_values(class_names[0]).plot(kind='barh', stacked=True, figsize=(9, 5.5),
                                                    edgecolor='black')
plt.title('Top 10 Features by Mean |SHAP Value| (all classes)')
plt.xlabel('Mean |SHAP value|')
plt.tight_layout()
plt.show()


# ## 5.2 SHAP Summary (Beeswarm) Plot for the High-Risk Class
# Each dot is one patient. Red = high feature value, blue = low feature value.
# Dots on the right increase the chance of **High** stroke risk.

shap.plots.beeswarm(shap_exp[:, :, high_idx], max_display=12, show=False)
plt.title('SHAP Beeswarm - High Stroke Risk')
plt.tight_layout()
plt.show()


# ## 5.3 SHAP Dependence Plot: Age

shap.plots.scatter(shap_exp[:, 'Age', high_idx], color=shap_exp[:, 'Blood_Pressure_Systolic', high_idx],
                   show=False)
plt.title('How Age Affects High Stroke Risk')
plt.tight_layout()
plt.show()


# ## 5.4 Local Explanation: Waterfall Plot for One High-Risk Patient
# The waterfall starts from the **base value** (average model output) and shows how each feature moves the prediction for this one patient.

pred_explain = model.predict(X_explain)
true_explain = le.transform(y_test.loc[X_explain.index])
candidates = np.where((pred_explain == high_idx) & (true_explain == high_idx))[0]
patient = candidates[0]

print("Patient index in test set:", X_explain.index[patient])
print("Actual class   :", class_names[true_explain[patient]])
print("Predicted class:", class_names[pred_explain[patient]])
probs = model.predict_proba(X_explain.iloc[[patient]])[0]
print("Probabilities  :", {c: round(float(p), 4) for c, p in zip(class_names, probs)})

shap.plots.waterfall(shap_exp[patient, :, high_idx], max_display=12, show=False)
plt.title('SHAP Waterfall - One High-Risk Patient')
plt.tight_layout()
plt.show()


# # Step 6: LIME (Local Interpretable Model-agnostic Explanations)
# LIME explains **one prediction at a time**. It creates many slightly changed copies of the patient, sees how the model's answer changes,
# and fits a simple linear model around that patient. LIME works with **any** model.

lime_explainer = lime.lime_tabular.LimeTabularExplainer(
    training_data=X_train_enc.values,
    feature_names=X_train_enc.columns.tolist(),
    class_names=class_names,
    mode='classification',
    random_state=42,
)


# ## 6.1 LIME Explanation for the Same High-Risk Patient

lime_exp_high = lime_explainer.explain_instance(
    X_explain.iloc[patient].values, model.predict_proba, num_features=10, labels=[high_idx])

print("LIME explanation (class = High):")
for rule, weight in lime_exp_high.as_list(label=high_idx):
    print(f"  {rule:45s} {weight:+.4f}")

fig = lime_exp_high.as_pyplot_figure(label=high_idx)
fig.set_size_inches(9, 5)
plt.title('LIME - Why this patient is High Risk')
plt.tight_layout()
plt.show()


# ## 6.2 LIME Explanation for a Low-Risk Patient

low_candidates = np.where((pred_explain == low_idx) & (true_explain == low_idx))[0]
low_patient = low_candidates[0]
print("Actual class   :", class_names[true_explain[low_patient]])
print("Predicted class:", class_names[pred_explain[low_patient]])

lime_exp_low = lime_explainer.explain_instance(
    X_explain.iloc[low_patient].values, model.predict_proba, num_features=10, labels=[low_idx])

print("\nLIME explanation (class = Low):")
for rule, weight in lime_exp_low.as_list(label=low_idx):
    print(f"  {rule:45s} {weight:+.4f}")

fig = lime_exp_low.as_pyplot_figure(label=low_idx)
fig.set_size_inches(9, 5)
plt.title('LIME - Why this patient is Low Risk')
plt.tight_layout()
plt.show()


# # Step 7: Comparing SHAP and LIME for the Same Patient

shap_top = (pd.Series(shap_exp.values[patient, :, high_idx], index=X_explain.columns)
            .abs().sort_values(ascending=False).head(8).index.tolist())
lime_features = [f for f, _ in lime_exp_high.as_map()[high_idx]]
lime_top = [X_train_enc.columns[i] for i in lime_features][:8]

compare = pd.DataFrame({'Rank': range(1, 9), 'SHAP Top Features': shap_top, 'LIME Top Features': lime_top})
print(compare.to_string(index=False))
common = set(shap_top) & set(lime_top)
print(f"\nFeatures found by both methods ({len(common)} of 8):", sorted(common))


summary = pd.DataFrame({
    'SHAP': ['Shapley values (game theory)', 'Global + Local', 'Fast for trees', 'Exact, adds up'],
    'LIME': ['Local linear model', 'Local only', 'Any model', 'Approximate'],
}, index=['Method', 'Scope', 'Speed / Support', 'Values'])
print(summary.to_string())

