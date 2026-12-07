#!/usr/bin/env python
# coding: utf-8

# # Experiment 05: Design and Implementation of a Leakage-Free Machine Learning Pipeline with Cross-Validation and Model Evaluation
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
print("\nTarget distribution:")
print(df['Stroke_Risk'].value_counts())


# # Step 2: Detecting Data Leakage
# **Data leakage** happens when the model gets information during training that it would not have in real life (for example, the answer itself, or information from the test data).
# Here we check which columns give away the target.

# ## 2.1 Stroke_Risk_Score decides the target directly

print(df.groupby('Stroke_Risk')['Stroke_Risk_Score'].agg(['min', 'max']))


# ## 2.2 Columns created after the risk is known

print("Doctor_Consultation_Needed vs Stroke_Risk:")
print(pd.crosstab(df['Doctor_Consultation_Needed'], df['Stroke_Risk']))
print("\nAI_Health_Recommendation vs Stroke_Risk (first rows):")
print(pd.crosstab(df['AI_Health_Recommendation'], df['Stroke_Risk']).head(8))


# ## 2.3 Effect of Leakage on Accuracy
# A model trained **with** the leakage columns looks almost perfect, but this is fake: these values are not available before the risk is known.

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score

leak_X = df[['Stroke_Risk_Score']]
y_all = df['Stroke_Risk']
Xa, Xb, ya, yb = train_test_split(leak_X, y_all, test_size=0.2, random_state=42, stratify=y_all)
leak_acc = accuracy_score(yb, DecisionTreeClassifier(random_state=42).fit(Xa, ya).predict(Xb))
print(f"Accuracy using only Stroke_Risk_Score (leakage): {leak_acc:.4f}")


# ## 2.4 Removing Leakage and ID Columns

leakage_cols = ['Patient_ID', 'Stroke_Risk_Score', 'AI_Health_Recommendation', 'Doctor_Consultation_Needed']

X = df.drop(columns=leakage_cols + ['Stroke_Risk'])
y = df['Stroke_Risk']
print("Features after removing leakage:", X.shape[1])


# # Step 3: Split the Data First
# The test set is separated **before any preprocessing** and is not touched until the final evaluation.

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

print("Train:", X_train.shape, " Test:", X_test.shape)
print("\nClass ratio in train:\n", (y_train.value_counts(normalize=True) * 100).round(2))
print("\nClass ratio in test:\n", (y_test.value_counts(normalize=True) * 100).round(2))


# # Step 4: Building the Leakage-Free Pipeline
# All preprocessing (imputation, scaling, encoding) is put **inside** a `Pipeline`.
# During cross-validation, the pipeline is fitted again on each training fold, so the validation fold never influences the median, mode or scaling values.

from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

num_cols = X_train.select_dtypes(include='number').columns.tolist()
cat_cols = X_train.select_dtypes(exclude='number').columns.tolist()

preprocessor = ColumnTransformer([
    ('num', Pipeline([('impute', SimpleImputer(strategy='median')),
                      ('scale', StandardScaler())]), num_cols),
    ('cat', Pipeline([('impute', SimpleImputer(strategy='most_frequent')),
                      ('onehot', OneHotEncoder(handle_unknown='ignore', drop='if_binary',
                                               sparse_output=False))]), cat_cols),
])

print("Numerical columns  :", len(num_cols))
print("Categorical columns:", len(cat_cols))


# ## 4.1 Wrong Way vs Right Way

from sklearn.model_selection import StratifiedKFold, cross_val_score
from sklearn.linear_model import LogisticRegression

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

# WRONG: preprocessing is fitted on the whole training set before cross-validation
X_train_wrong = preprocessor.fit_transform(X_train)
wrong = cross_val_score(LogisticRegression(max_iter=2000, random_state=42),
                        X_train_wrong, y_train, cv=cv, scoring='accuracy')

# RIGHT: preprocessing is inside the pipeline and refitted on every fold
right_pipe = Pipeline([('preprocess', preprocessor),
                       ('model', LogisticRegression(max_iter=2000, random_state=42))])
right = cross_val_score(right_pipe, X_train, y_train, cv=cv, scoring='accuracy')

print(f"Wrong way (leaky) CV accuracy : {wrong.mean():.4f}")
print(f"Right way (pipeline) CV accuracy: {right.mean():.4f}")
print("\nThe numbers are close here, but only the pipeline result is an honest estimate,")
print("because the validation folds were never used to fit the preprocessing.")


# # Step 5: Stratified 5-Fold Cross-Validation of Multiple Models
# Each model is evaluated on 5 different train/validation splits of the training data.
# We report the **mean and standard deviation** of accuracy, macro precision, macro recall and macro F1.

from sklearn.model_selection import cross_validate
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import RandomForestClassifier, HistGradientBoostingClassifier

models = {
    'Logistic Regression': LogisticRegression(max_iter=2000, random_state=42),
    'KNN': KNeighborsClassifier(n_neighbors=5),
    'Naive Bayes': GaussianNB(),
    'Decision Tree': DecisionTreeClassifier(max_depth=8, random_state=42),
    'Random Forest': RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1),
    'Gradient Boosting': HistGradientBoostingClassifier(random_state=42),
}
scoring = {'accuracy': 'accuracy', 'precision': 'precision_macro',
           'recall': 'recall_macro', 'f1': 'f1_macro'}

cv_rows, fold_acc = [], {}
for name, model in models.items():
    pipe = Pipeline([('preprocess', preprocessor), ('model', model)])
    res = cross_validate(pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
    fold_acc[name] = res['test_accuracy']
    cv_rows.append({
        'Model': name,
        'Accuracy': f"{res['test_accuracy'].mean():.4f} ± {res['test_accuracy'].std():.4f}",
        'Precision': round(res['test_precision'].mean(), 4),
        'Recall': round(res['test_recall'].mean(), 4),
        'F1 (mean)': round(res['test_f1'].mean(), 4),
    })

cv_results = pd.DataFrame(cv_rows).sort_values('F1 (mean)', ascending=False).reset_index(drop=True)
cv_results


plt.figure(figsize=(11, 5))
sns.boxplot(data=pd.DataFrame(fold_acc), palette='Set2')
plt.title('5-Fold Cross-Validation Accuracy of Each Model')
plt.ylabel('Accuracy')
plt.xticks(rotation=15)
plt.grid(axis='y', alpha=0.3)
plt.tight_layout()
plt.show()


# # Step 6: Hyperparameter Tuning with GridSearchCV
# The search is also done with cross-validation on the **training data only**, and the preprocessing stays inside the pipeline.

from sklearn.model_selection import GridSearchCV

gb_pipe = Pipeline([('preprocess', preprocessor),
                    ('model', HistGradientBoostingClassifier(random_state=42))])

param_grid = {
    'model__learning_rate': [0.05, 0.1],
    'model__max_iter': [100, 200],
}

grid = GridSearchCV(gb_pipe, param_grid, cv=cv, scoring='f1_macro', n_jobs=-1)
grid.fit(X_train, y_train)

print("Best parameters:", grid.best_params_)
print(f"Best CV macro F1: {grid.best_score_:.4f}")
print(pd.DataFrame(grid.cv_results_)[['params', 'mean_test_score', 'std_test_score']]
      .sort_values('mean_test_score', ascending=False).to_string(index=False))


# # Step 7: Ensemble Model (Soft Voting)

from sklearn.ensemble import VotingClassifier

voting = VotingClassifier(estimators=[
    ('lr', LogisticRegression(max_iter=2000, random_state=42)),
    ('rf', RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)),
    ('gb', HistGradientBoostingClassifier(random_state=42,
                                          learning_rate=grid.best_params_['model__learning_rate'],
                                          max_iter=grid.best_params_['model__max_iter'])),
], voting='soft')

vote_pipe = Pipeline([('preprocess', preprocessor), ('model', voting)])
vote_cv = cross_validate(vote_pipe, X_train, y_train, cv=cv, scoring=scoring, n_jobs=-1)
print(f"Soft Voting CV accuracy: {vote_cv['test_accuracy'].mean():.4f} ± {vote_cv['test_accuracy'].std():.4f}")
print(f"Soft Voting CV macro F1: {vote_cv['test_f1'].mean():.4f}")


# # Step 8: Final Evaluation on the Untouched Test Set
# The final models are trained on the full training set and tested **once** on the test set.

from sklearn.metrics import precision_score, recall_score, f1_score, classification_report, confusion_matrix

final_models = {
    'Logistic Regression': right_pipe,
    'Tuned Gradient Boosting': grid.best_estimator_,
    'Soft Voting Ensemble': vote_pipe,
}

test_rows = []
for name, pipe in final_models.items():
    pipe.fit(X_train, y_train)
    pred = pipe.predict(X_test)
    test_rows.append({'Model': name,
                      'Test Accuracy': round(accuracy_score(y_test, pred), 4),
                      'Precision': round(precision_score(y_test, pred, average='macro'), 4),
                      'Recall': round(recall_score(y_test, pred, average='macro'), 4),
                      'F1 Score': round(f1_score(y_test, pred, average='macro'), 4)})

test_results = pd.DataFrame(test_rows).sort_values('F1 Score', ascending=False).reset_index(drop=True)
test_results


best_name = test_results.iloc[0]['Model']
best_pipe = final_models[best_name]
best_pred = best_pipe.predict(X_test)
labels = ['Low', 'Moderate', 'High']

print("Best final model:", best_name)
print("\n", classification_report(y_test, best_pred, labels=labels))

cm = confusion_matrix(y_test, best_pred, labels=labels)
plt.figure(figsize=(5.5, 4.5))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', xticklabels=labels, yticklabels=labels)
plt.title(f'Confusion Matrix - {best_name}')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.tight_layout()
plt.show()


# ## 8.1 ROC Curves (One-vs-Rest)

from sklearn.preprocessing import label_binarize
from sklearn.metrics import roc_curve, roc_auc_score

proba = best_pipe.predict_proba(X_test)
classes = list(best_pipe.classes_)
Y_test = label_binarize(y_test, classes=classes)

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
print("Macro ROC-AUC:", round(roc_auc_score(y_test, proba, multi_class='ovr', average='macro'), 4))


# ## 8.2 Cross-Validation vs Test Score (overfitting check)

check = pd.DataFrame({
    'Model': ['Tuned Gradient Boosting', 'Soft Voting Ensemble'],
    'CV Macro F1': [round(grid.best_score_, 4), round(vote_cv['test_f1'].mean(), 4)],
    'Test Macro F1': [test_results.set_index('Model').loc['Tuned Gradient Boosting', 'F1 Score'],
                      test_results.set_index('Model').loc['Soft Voting Ensemble', 'F1 Score']],
})
check['Difference'] = (check['Test Macro F1'] - check['CV Macro F1']).round(4)
print(check.to_string(index=False))
print("\nA small difference means the CV estimate was reliable and the model is not overfitting.")


# # Step 9: Save the Final Pipeline

import joblib

joblib.dump(best_pipe, 'stroke_risk_pipeline.pkl')
loaded = joblib.load('stroke_risk_pipeline.pkl')

sample = X_test.iloc[[0]]
print("Saved and loaded: stroke_risk_pipeline.pkl")
print("Prediction for one test patient:", loaded.predict(sample)[0])
print("Actual value                    :", y_test.iloc[0])

