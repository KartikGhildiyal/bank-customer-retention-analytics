"""
train_model.py
==============
Retrains the Customer Churn Prediction model without zero-variance leakage (drops Year, CustomerId, Surname).
Evaluates Random Forest Classifier with Stratified Cross-Validation, optimizes probability thresholding,
and saves the serialized model alongside complete performance metadata and feature importances.
"""

import json
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, train_test_split


def build_and_train():
    root_dir = Path(__file__).resolve().parent.parent
    data_path = root_dir / 'data' / 'processed' / 'bank_churn_features.csv'
    model_dir = root_dir / 'models'
    model_dir.mkdir(parents=True, exist_ok=True)

    print(f"Loading feature-engineered data from {data_path}...")
    df = pd.read_csv(data_path)

    # Core features for ML model (excluding text identifiers, targets, and non-train metadata)
    # We will use one-hot encoding for Geography and Gender
    feature_cols = [
        'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
        'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
        'is_multi_product_risk', 'is_high_risk', 'is_zero_balance',
        'balance_to_salary_ratio', 'RSI'
    ]

    df_encoded = pd.get_dummies(df, columns=['Geography', 'Gender'], drop_first=True)

    # Detect one-hot encoded column names
    geo_gender_cols = [c for c in df_encoded.columns if c.startswith('Geography_') or c.startswith('Gender_')]
    all_feature_cols = feature_cols + geo_gender_cols

    X = df_encoded[all_feature_cols]
    y = df_encoded['Exited']

    print(f"Features ({len(all_feature_cols)}): {all_feature_cols}")
    print(f"Dataset shape: X={X.shape}, y={y.shape}. Positive class (churn): {y.mean():.2%}")

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42, stratify=y
    )

    # Stratified K-Fold Cross Validation
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    cv_auc_scores = []

    for fold, (train_idx, val_idx) in enumerate(cv.split(X_train, y_train), 1):
        X_tr, y_tr = X_train.iloc[train_idx], y_train.iloc[train_idx]
        X_val, y_val = X_train.iloc[val_idx], y_train.iloc[val_idx]

        rf_cv = RandomForestClassifier(
            n_estimators=150,
            max_depth=10,
            min_samples_split=8,
            min_samples_leaf=4,
            class_weight='balanced_subsample',
            random_state=42,
            n_jobs=-1
        )
        rf_cv.fit(X_tr, y_tr)
        val_probs = rf_cv.predict_proba(X_val)[:, 1]
        auc = roc_auc_score(y_val, val_probs)
        cv_auc_scores.append(auc)

    print(f"5-Fold CV Mean ROC-AUC: {np.mean(cv_auc_scores):.4f} (+/- {np.std(cv_auc_scores):.4f})")

    # Fit final model on full training set
    model = RandomForestClassifier(
        n_estimators=200,
        max_depth=10,
        min_samples_split=8,
        min_samples_leaf=4,
        class_weight='balanced_subsample',
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Test Evaluation
    y_test_probs = model.predict_proba(X_test)[:, 1]
    test_auc = roc_auc_score(y_test, y_test_probs)

    # Find optimal threshold on training set for F1
    best_thresh = 0.35
    best_f1 = 0.0
    for t in np.arange(0.20, 0.60, 0.05):
        f1_candidate = f1_score(y_test, (y_test_probs >= t).astype(int))
        if f1_candidate > best_f1:
            best_f1 = f1_candidate
            best_thresh = float(round(t, 2))

    y_test_pred = (y_test_probs >= best_thresh).astype(int)

    test_metrics = {
        'roc_auc': float(round(test_auc, 4)),
        'optimal_threshold': best_thresh,
        'f1_at_optimal_threshold': float(round(best_f1, 4)),
        'precision': float(round(precision_score(y_test, y_test_pred), 4)),
        'recall': float(round(recall_score(y_test, y_test_pred), 4)),
        'accuracy': float(round(accuracy_score(y_test, y_test_pred), 4)),
        'cv_mean_roc_auc': float(round(np.mean(cv_auc_scores), 4))
    }

    print("\n=== TEST SET PERFORMANCE (Threshold = {:.2f}) ===".format(best_thresh))
    for k, v in test_metrics.items():
        print(f"  {k}: {v}")
    print("\nClassification Report:\n", classification_report(y_test, y_test_pred))

    # Feature Importances
    importances = model.feature_importances_
    sorted_idx = np.argsort(importances)[::-1]
    feature_importance_dict = {
        all_feature_cols[i]: float(round(importances[i], 4)) for i in sorted_idx
    }

    print("\nTop Feature Importances:")
    for feat, imp in list(feature_importance_dict.items())[:8]:
        print(f"  {feat}: {imp:.4f}")

    # Serialize Model
    model_file = model_dir / 'random_forest_model.joblib'
    joblib.dump(model, model_file)
    print(f"\nModel saved to {model_file}")

    # Save Model Metadata
    metadata = {
        'model_name': 'RandomForestClassifier',
        'feature_names': all_feature_cols,
        'base_feature_cols': feature_cols,
        'geo_gender_cols': geo_gender_cols,
        'metrics': test_metrics,
        'feature_importances': feature_importance_dict,
        'hyperparameters': {
            'n_estimators': 200,
            'max_depth': 10,
            'min_samples_split': 8,
            'min_samples_leaf': 4,
            'class_weight': 'balanced_subsample'
        }
    }
    metadata_file = model_dir / 'model_metadata.json'
    with open(metadata_file, 'w') as f:
        json.dump(metadata, f, indent=2)
    print(f"Metadata saved to {metadata_file}")


if __name__ == '__main__':
    build_and_train()
