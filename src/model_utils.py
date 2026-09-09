import joblib
import pandas as pd

def load_trained_model(model_path='models/random_forest_model.joblib'):
    """Loads the serialized model artifact."""
    return joblib.load(model_path)

def predict_churn_with_threshold(model, X, threshold=0.35):
    """
    Generates binary churn predictions based on a custom probability threshold.
    Returns probabilities and custom binary predictions.
    """
    # Extract probability of class 1 (churn)
    churn_probabilities = model.predict_proba(X)[:, 1]
    
    # Apply custom sensitivity threshold
    predictions = (churn_probabilities >= threshold).astype(int)
    
    return churn_probabilities, predictions


    