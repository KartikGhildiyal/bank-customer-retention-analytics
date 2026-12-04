"""
feature_engineering.py
======================
Behavioral Feature Engineering Pipeline for Bank Customer Retention Analytics.
Transforms raw customer banking records into rich behavioral, relationship,
and risk indicators without side-effects upon import.
"""

from pathlib import Path
import numpy as np
import pandas as pd


def calculate_rsi_score(df: pd.DataFrame) -> pd.Series:
    """
    Computes the Relationship Strength Index (RSI), a composite behavioral score (0 - 100).
    Dimensions:
      1. Digital & Operational Activity (35 pts): IsActiveMember == 1
      2. Product Depth & Alignment (35 pts):
         - 2 products (Optimal sweet spot): 35 pts
         - 1 product (Single-product exposure): 20 pts
         - 3 products (Dissatisfied/bundled anomaly): 5 pts
         - 4 products (Critical churn cluster): 0 pts
      3. Tenure Loyalty (15 pts): (Tenure / 10) * 15 pts
      4. Card Utilization (15 pts):
         - Active Cardholder (HasCrCard==1 & IsActiveMember==1): 15 pts
         - Inactive Cardholder (HasCrCard==1 & IsActiveMember==0): 5 pts
         - Non-cardholder: 0 pts
    """
    activity_score = df['IsActiveMember'] * 35.0

    product_map = {1: 20.0, 2: 35.0, 3: 5.0, 4: 0.0}
    product_score = df['NumOfProducts'].map(product_map).fillna(0.0)

    tenure_score = (df['Tenure'].clip(0, 10) / 10.0) * 15.0

    card_score = np.where(
        (df['HasCrCard'] == 1) & (df['IsActiveMember'] == 1), 15.0,
        np.where(df['HasCrCard'] == 1, 5.0, 0.0)
    )

    rsi = activity_score + product_score + tenure_score + card_score
    return rsi.round(1).clip(0.0, 100.0)


def classify_relationship_tier(rsi_series: pd.Series) -> pd.Series:
    """Classifies RSI into qualitative relationship strength tiers."""
    conditions = [
        rsi_series >= 75.0,
        (rsi_series >= 50.0) & (rsi_series < 75.0),
        (rsi_series >= 30.0) & (rsi_series < 50.0),
        rsi_series < 30.0
    ]
    labels = [
        'Tier 1: Sticky / Core',
        'Tier 2: Established',
        'Tier 3: Vulnerable',
        'Tier 4: Disengaged / High-Risk'
    ]
    return pd.Series(np.select(conditions, labels, default='Tier 3: Vulnerable'), index=rsi_series.index)


def classify_engagement_profile(df: pd.DataFrame, balance_threshold: float = 50000.0) -> pd.Series:
    """
    Assigns the 4 primary engagement classification profiles defined in documentation:
      1. Active Engaged: Active member with optimal product depth (2 products)
      2. Inactive Disengaged: Inactive member with single product
      3. Active Low-Product: Active member with single product (cross-sell target)
      4. Inactive High-Balance: Inactive member holding high balance (silent churn risk)
      5. Multi-Product Overloaded: 3+ products (extreme risk)
      6. Standard / Other
    """
    conditions = [
        (df['NumOfProducts'] >= 3),
        (df['IsActiveMember'] == 0) & (df['Balance'] >= balance_threshold),
        (df['IsActiveMember'] == 1) & (df['NumOfProducts'] == 2),
        (df['IsActiveMember'] == 0) & (df['NumOfProducts'] == 1),
        (df['IsActiveMember'] == 1) & (df['NumOfProducts'] == 1)
    ]
    labels = [
        'Over-Bundled (3+ Products)',
        'Inactive High-Balance',
        'Active Engaged (2 Products)',
        'Inactive Disengaged (1 Product)',
        'Active Low-Product (1 Product)'
    ]
    return pd.Series(np.select(conditions, labels, default='Standard Active/Other'), index=df.index)


def detect_salary_balance_mismatch(df: pd.DataFrame) -> pd.Series:
    """
    Detects financial mismatch archetypes:
      - Dormant High-Earner: Salary > 100k but Balance == 0 (Secondary bank account leakage)
      - Silent Wealth Risk: Balance > 100k but Inactive (Substantial capital sitting idle)
      - Engaged Capital: Balance > 50k and Active (Core primary banking)
      - Lean Active: Balance == 0 and Active (Active transactional checking)
      - Low-Balance Disengaged: Balance == 0 and Inactive (Stagnant account)
    """
    conditions = [
        (df['EstimatedSalary'] >= 100000) & (df['Balance'] == 0),
        (df['Balance'] >= 100000) & (df['IsActiveMember'] == 0),
        (df['Balance'] >= 50000) & (df['IsActiveMember'] == 1),
        (df['Balance'] == 0) & (df['IsActiveMember'] == 1),
        (df['Balance'] == 0) & (df['IsActiveMember'] == 0)
    ]
    labels = [
        'Dormant High-Earner (Zero Balance)',
        'Silent Wealth Risk (High Bal + Inactive)',
        'Engaged Capital (High Bal + Active)',
        'Lean Active (Zero Bal + Active)',
        'Low-Balance Disengaged'
    ]
    return pd.Series(np.select(conditions, labels, default='Standard Account'), index=df.index)


def add_retention_features(df: pd.DataFrame) -> pd.DataFrame:
    """
    Full feature pipeline transforming input DataFrame.
    Returns enriched DataFrame with behavioral indices, profiles, and risk flags.
    """
    df_out = df.copy()

    # Drop zero-variance or leak columns if present
    if 'Year' in df_out.columns:
        df_out = df_out.drop(columns=['Year'])

    # 1. Behavioral & Risk Indicators
    df_out['is_multi_product_risk'] = (df_out['NumOfProducts'] >= 3).astype(int)
    df_out['is_single_product'] = (df_out['NumOfProducts'] == 1).astype(int)
    df_out['is_optimal_product'] = (df_out['NumOfProducts'] == 2).astype(int)
    df_out['is_high_risk'] = ((df_out['Balance'] > 50000) & (df_out['IsActiveMember'] == 0)).astype(int)
    df_out['is_zero_balance'] = (df_out['Balance'] == 0).astype(int)

    # 2. Financial ratios
    df_out['balance_to_salary_ratio'] = (df_out['Balance'] / (df_out['EstimatedSalary'] + 1.0)).round(3)

    # 3. Categorical Demographic and Financial Bins
    df_out['age_group'] = pd.cut(
        df_out['Age'],
        bins=[17, 30, 45, 60, 100],
        labels=['Under 30', '30-45', '46-60', 'Over 60']
    ).astype(str)

    df_out['balance_tier'] = pd.cut(
        df_out['Balance'],
        bins=[-1, 1, 50000, 100000, 150000, 1000000],
        labels=['Zero Balance', '<$50K', '$50K-$100K', '$100K-$150K', '>$150K']
    ).astype(str)

    # 4. Relationship Strength Index (RSI)
    df_out['RSI'] = calculate_rsi_score(df_out)
    df_out['relationship_tier'] = classify_relationship_tier(df_out['RSI'])

    # 5. Engagement Classification Profiles
    df_out['engagement_profile'] = classify_engagement_profile(df_out)

    # 6. Salary-Balance Mismatch Archetype
    df_out['mismatch_archetype'] = detect_salary_balance_mismatch(df_out)

    return df_out


if __name__ == '__main__':
    root_dir = Path(__file__).resolve().parent.parent
    raw_path = root_dir / 'data' / 'raw' / 'European_Bank.csv'
    processed_cleaned_path = root_dir / 'data' / 'processed' / 'European_Bank_cleaned.csv'
    features_path = root_dir / 'data' / 'processed' / 'bank_churn_features.csv'

    print(f"Loading data from {raw_path}...")
    df_raw = pd.read_csv(raw_path)

    # Save cleaned without Year
    df_clean = df_raw.drop(columns=['Year'], errors='ignore')
    processed_cleaned_path.parent.mkdir(parents=True, exist_ok=True)
    df_clean.to_csv(processed_cleaned_path, index=False)
    print(f"Cleaned dataset saved to {processed_cleaned_path} (shape: {df_clean.shape})")

    # Generate enriched features
    df_enriched = add_retention_features(df_raw)
    df_enriched.to_csv(features_path, index=False)
    print(f"Enriched features saved to {features_path} (shape: {df_enriched.shape})")
    print(f"Engagement profile breakdown:\n{df_enriched['engagement_profile'].value_counts()}")
    print(f"RSI Mean: {df_enriched['RSI'].mean():.1f}, Median: {df_enriched['RSI'].median():.1f}")
