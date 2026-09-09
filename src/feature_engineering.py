import pandas as pd
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
DATA_PATH = (
    BASE_DIR.parent / "data" / "processed" / "European_Bank_cleaned.csv"
)
df = pd.read_csv(DATA_PATH)

def customer_risk_feat(df):
    df = df.copy()
    df['is_multi_product_risk'] = (df['NumOfProducts'] >= 3).astype(int)
    df['is_high_risk'] = ((df['Balance'] > 50000) & (df['IsActiveMember'] == 0)).astype(int)
    return df

    
new_df = customer_risk_feat(df)
new_df.to_csv('./data/processed/bank_churn_features.csv', index=False)
print(new_df)
