"""
model_utils.py
==============
Safe Machine Learning Inference, Threshold Calibration, Feature Alignment,
Risk Band Stratification, and Explainability Engine for Bank Customer Retention.
"""

import json
from pathlib import Path
from typing import Any, Dict, List, Tuple
import joblib
import numpy as np
import pandas as pd


ROOT_DIR = Path(__file__).resolve().parent.parent
MODEL_PATH = ROOT_DIR / 'models' / 'random_forest_model.joblib'
METADATA_PATH = ROOT_DIR / 'models' / 'model_metadata.json'


def load_trained_model(model_path: str = str(MODEL_PATH)):
    """Loads the serialized model artifact."""
    return joblib.load(model_path)


def load_model_metadata(metadata_path: str = str(METADATA_PATH)) -> Dict[str, Any]:
    """Loads metadata including feature names, test metrics, and feature importances."""
    if Path(metadata_path).exists():
        with open(metadata_path, 'r') as f:
            return json.load(f)
    return {}


def prepare_customer_features(customer_dict: Dict[str, Any], expected_features: List[str] = None) -> pd.DataFrame:
    """
    Transforms a single customer input dictionary into an aligned feature vector
    matching the trained model's exact schema. Automatically handles:
      - Geography one-hot encoding (Geography_Germany, Geography_Spain)
      - Gender one-hot encoding (Gender_Male)
      - Behavioral indicators (is_multi_product_risk, is_high_risk, is_zero_balance)
      - Financial ratios (balance_to_salary_ratio)
      - Relationship Strength Index (RSI)
    """
    if expected_features is None:
        meta = load_model_metadata()
        expected_features = meta.get('feature_names', [
            'CreditScore', 'Age', 'Tenure', 'Balance', 'NumOfProducts',
            'HasCrCard', 'IsActiveMember', 'EstimatedSalary',
            'is_multi_product_risk', 'is_high_risk', 'is_zero_balance',
            'balance_to_salary_ratio', 'RSI',
            'Geography_Germany', 'Geography_Spain', 'Gender_Male'
        ])

    geo = customer_dict.get('Geography', 'France')
    gender = customer_dict.get('Gender', 'Female')
    balance = float(customer_dict.get('Balance', 0.0))
    salary = float(customer_dict.get('EstimatedSalary', 50000.0))
    num_products = int(customer_dict.get('NumOfProducts', 1))
    is_active = int(customer_dict.get('IsActiveMember', 1))
    has_card = int(customer_dict.get('HasCrCard', 1))
    tenure = int(customer_dict.get('Tenure', 5))
    credit_score = int(customer_dict.get('CreditScore', 650))
    age = int(customer_dict.get('Age', 40))

    # Calculate RSI
    product_map = {1: 20.0, 2: 35.0, 3: 5.0, 4: 0.0}
    product_score = product_map.get(num_products, 0.0)
    activity_score = is_active * 35.0
    tenure_score = (min(max(tenure, 0), 10) / 10.0) * 15.0
    card_score = 15.0 if (has_card == 1 and is_active == 1) else (5.0 if has_card == 1 else 0.0)
    rsi = round(activity_score + product_score + tenure_score + card_score, 1)

    record = {
        'CreditScore': credit_score,
        'Age': age,
        'Tenure': tenure,
        'Balance': balance,
        'NumOfProducts': num_products,
        'HasCrCard': has_card,
        'IsActiveMember': is_active,
        'EstimatedSalary': salary,
        'is_multi_product_risk': 1 if num_products >= 3 else 0,
        'is_high_risk': 1 if (balance > 50000.0 and is_active == 0) else 0,
        'is_zero_balance': 1 if balance == 0.0 else 0,
        'balance_to_salary_ratio': round(balance / (salary + 1.0), 3),
        'RSI': rsi,
        'Geography_Germany': 1 if geo == 'Germany' else 0,
        'Geography_Spain': 1 if geo == 'Spain' else 0,
        'Gender_Male': 1 if gender == 'Male' else 0
    }

    df_row = pd.DataFrame([record])
    # Enforce column order
    return df_row[[col for col in expected_features if col in df_row.columns]]


def predict_churn_with_threshold(
    model,
    X: pd.DataFrame,
    threshold: float = 0.35
) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    """
    Generates churn probability, thresholded binary predictions, and qualitative risk tiers.
    Risk Tiers:
      - Low: < 20%
      - Moderate: 20% - 40%
      - Elevated: 40% - 60%
      - Critical: >= 60%
    """
    churn_probabilities = model.predict_proba(X)[:, 1]
    predictions = (churn_probabilities >= threshold).astype(int)

    risk_tiers = []
    for p in churn_probabilities:
        if p < 0.20:
            risk_tiers.append("Low Risk")
        elif p < 0.40:
            risk_tiers.append("Moderate Risk")
        elif p < 0.60:
            risk_tiers.append("Elevated Risk")
        else:
            risk_tiers.append("Critical Risk")

    return churn_probabilities, predictions, risk_tiers


def explain_prediction(customer_dict: Dict[str, Any], prob: float) -> List[Dict[str, str]]:
    """
    Generates behavioral driver attributions explaining the prediction.
    """
    drivers = []
    num_products = int(customer_dict.get('NumOfProducts', 1))
    is_active = int(customer_dict.get('IsActiveMember', 1))
    balance = float(customer_dict.get('Balance', 0.0))
    age = int(customer_dict.get('Age', 40))
    geo = customer_dict.get('Geography', 'France')

    if num_products >= 3:
        drivers.append({
            'factor': f"Over-Bundled Product Portfolio ({num_products} products)",
            'impact': "Severe Risk (+)",
            'detail': "Portfolio with 3+ products exhibits >82% historical churn across the bank."
        })
    elif num_products == 1:
        drivers.append({
            'factor': "Single-Product Account Exposure",
            'impact': "Elevated Risk (+)",
            'detail': "Customers with only 1 product have a 27.7% churn rate, lacking primary bank stickiness."
        })
    elif num_products == 2:
        drivers.append({
            'factor': "Optimal Product Depth (2 Products)",
            'impact': "Protective (-)",
            'detail': "Customers with exactly 2 products enjoy the lowest churn rate (7.6%)."
        })

    if is_active == 0:
        if balance >= 50000:
            drivers.append({
                'factor': f"Disengaged High-Balance Account (${balance:,.0f})",
                'impact': "Severe Risk (+)",
                'detail': "Disengaged affluent customers churn at 31.4%, representing high capital flight vulnerability."
            })
        else:
            drivers.append({
                'factor': "Inactive Account Status",
                'impact': "Elevated Risk (+)",
                'detail': "Inactive members churn at 1.88x the rate of active digital/transacting customers."
            })
    else:
        drivers.append({
            'factor': "Active Digital / Transacting Member",
            'impact': "Protective (-)",
            'detail': "Active engagement reduces baseline churn probability by nearly 50%."
        })

    if geo == 'Germany':
        drivers.append({
            'factor': "German Market Region",
            'impact': "Elevated Risk (+)",
            'detail': "Germany exhibits a 32.4% regional churn rate, double France and Spain."
        })

    if age >= 50:
        drivers.append({
            'factor': f"Mature Age Cohort ({age} years old)",
            'impact': "Elevated Risk (+)",
            'detail': "Customers aged 50+ exhibit significantly higher churn propensity across European retail branches."
        })

    return drivers


def recommend_retention_action(customer_dict: Dict[str, Any], prob: float) -> Dict[str, Any]:
    """
    Generates a personalized, prescriptive retention intervention playbook.
    """
    num_products = int(customer_dict.get('NumOfProducts', 1))
    is_active = int(customer_dict.get('IsActiveMember', 1))
    balance = float(customer_dict.get('Balance', 0.0))

    if prob >= 0.50:
        urgency = "IMMEDIATE (48-Hour SLA)"
        status_color = "red"
        if balance >= 80000:
            strategy = "Priority Wealth Relationship Intervention"
            actions = [
                "Assign designated Private Wealth Manager for in-person or direct phone consultation.",
                "Review high-yield savings or fixed-term deposit yields to match competitor rates.",
                "Waive quarterly account maintenance and wire transfer fees for 12 months.",
                "Audit recent branch/digital complaint tickets for unresolved service friction."
            ]
        elif num_products >= 3:
            strategy = "Product Simplification & Fee Consolidation"
            actions = [
                "Schedule a customer service review to identify unused or conflicting product fees.",
                "Offer a consolidated primary account package with zero bundle surcharges.",
                "Provide direct credit for redundant maintenance charges."
            ]
        else:
            strategy = "Targeted Digital Re-Engagement & Retention Incentive"
            actions = [
                "Deploy proactive retention email offer with cash-back deposit bonus.",
                "Trigger automated push notifications for mobile banking features.",
                "Offer personalized consultation to switch payroll / direct deposit to this account."
            ]
    elif prob >= 0.25:
        urgency = "PROACTIVE (Within 14 Days)"
        status_color = "orange"
        if num_products == 1:
            strategy = "Strategic Cross-Sell to Optimal 2-Product Sweet Spot"
            actions = [
                "Recommend companion high-yield savings or recurring investment plan.",
                "Offer 3 months free premium debit perks upon activating second product.",
                "Send personalized financial health checkup via mobile app."
            ]
        else:
            strategy = "Relationship Deepening & Digital Activation"
            actions = [
                "Encourage digital wallet enrollment (Apple Pay / Google Wallet).",
                "Enroll in automated utility bill pay or direct debit incentives.",
                "Send quarterly market insights and portfolio review."
            ]
    else:
        urgency = "MAINTAIN / STANDARD"
        status_color = "green"
        strategy = "Loyalty Recognition & Value Reinforcement"
        actions = [
            "Maintain standard relationship monitoring.",
            "Include in annual VIP customer appreciation program.",
            "Periodically survey satisfaction on mobile banking experience."
        ]

    return {
        'urgency': urgency,
        'strategy': strategy,
        'actions': actions,
        'status_color': status_color
    }