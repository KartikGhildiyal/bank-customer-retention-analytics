"""
data_loader.py
==============
Data loading, caching, and preprocessing utility for Streamlit and analytics modules.
"""

from pathlib import Path
import pandas as pd
import streamlit as st

ROOT_DIR = Path(__file__).resolve().parent.parent
PROCESSED_DATA_PATH = ROOT_DIR / 'data' / 'processed' / 'bank_churn_features.csv'
RAW_DATA_PATH = ROOT_DIR / 'data' / 'raw' / 'European_Bank.csv'


@st.cache_data
def load_data(file_path: str = None) -> pd.DataFrame:
    """
    Loads and caches the feature-engineered dataset for Streamlit.
    If the processed features file does not exist, it automatically
    generates it from raw data using the feature engineering pipeline.
    """
    target_path = Path(file_path) if file_path else PROCESSED_DATA_PATH

    if not target_path.exists():
        if RAW_DATA_PATH.exists():
            from src.feature_engineering import add_retention_features
            raw_df = pd.read_csv(RAW_DATA_PATH)
            df = add_retention_features(raw_df)
            target_path.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(target_path, index=False)
            return df
        else:
            raise FileNotFoundError(f"Neither {target_path} nor {RAW_DATA_PATH} exists.")

    df = pd.read_csv(target_path)
    return df


@st.cache_data
def get_filtered_data(
    df: pd.DataFrame,
    countries: list = None,
    genders: list = None,
    age_range: tuple = None,
    balance_range: tuple = None,
    is_active: list = None,
    num_products: list = None
) -> pd.DataFrame:
    """Applies sidebar filters to the dataset."""
    filtered_df = df.copy()

    if countries:
        filtered_df = filtered_df[filtered_df['Geography'].isin(countries)]
    if genders:
        filtered_df = filtered_df[filtered_df['Gender'].isin(genders)]
    if age_range:
        filtered_df = filtered_df[
            (filtered_df['Age'] >= age_range[0]) & (filtered_df['Age'] <= age_range[1])
        ]
    if balance_range:
        filtered_df = filtered_df[
            (filtered_df['Balance'] >= balance_range[0]) & (filtered_df['Balance'] <= balance_range[1])
        ]
    if is_active is not None and len(is_active) > 0:
        filtered_df = filtered_df[filtered_df['IsActiveMember'].isin(is_active)]
    if num_products is not None and len(num_products) > 0:
        filtered_df = filtered_df[filtered_df['NumOfProducts'].isin(num_products)]

    return filtered_df