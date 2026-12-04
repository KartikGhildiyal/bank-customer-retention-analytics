import pytest
import pandas as pd
import numpy as np
import sys
from pathlib import Path

# Add project root to sys.path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from src.feature_engineering import add_retention_features
from src.kpi_calculator import calculate_all_kpis

@pytest.fixture
def sample_data():
    return pd.DataFrame({
        'CustomerId': [1, 2, 3],
        'Surname': ['A', 'B', 'C'],
        'CreditScore': [600, 700, 800],
        'Geography': ['France', 'Spain', 'Germany'],
        'Gender': ['Male', 'Female', 'Male'],
        'Age': [30, 40, 50],
        'Tenure': [2, 5, 8],
        'Balance': [0, 50000, 100000],
        'NumOfProducts': [1, 2, 3],
        'HasCrCard': [1, 0, 1],
        'IsActiveMember': [1, 0, 1],
        'EstimatedSalary': [50000, 100000, 150000],
        'Exited': [0, 1, 0]
    })

def test_feature_engineering_pipeline(sample_data):
    df_enriched = add_retention_features(sample_data)
    assert 'RSI' in df_enriched.columns
    assert 'engagement_profile' in df_enriched.columns
    assert 'mismatch_archetype' in df_enriched.columns
    assert df_enriched.shape[0] == 3

def test_kpi_calculations(sample_data):
    df_enriched = add_retention_features(sample_data)
    kpis = calculate_all_kpis(df_enriched)
    assert 'engagement_retention_ratio' in kpis
    assert 'product_depth_index' in kpis
    assert 'high_balance_disengagement_rate' in kpis
    assert 'credit_card_stickiness_score' in kpis
    assert 'relationship_strength_index' in kpis
