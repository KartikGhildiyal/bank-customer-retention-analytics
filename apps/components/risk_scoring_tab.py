"""
risk_scoring_tab.py
===================
Core Module 4: Real-Time Machine Learning Churn Risk Predictor & Explainability Engine.
Outputs:
1. Churn Flight Risk Probability (%)
2. Relationship Strength Index (RSI) Score
3. Interactive Plotly Risk Gauge Meter
4. AI-driven Behavioral Driver Attribution
5. Prescriptive 48-Hour Retention Action Playbook
"""

import streamlit as st
import pandas as pd
import numpy as np

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from src.model_utils import (
    prepare_customer_features,
    predict_churn_with_threshold,
    explain_prediction,
    recommend_retention_action,
    load_model_metadata
)


def render_risk_scoring_tab(model):
    """Renders real-time customer risk scoring panel."""

    st.markdown("### 🎯 Real-Time Customer Flight Risk Predictor")
    st.write(
        "Enter individual customer profile metrics to generate calibrated flight risk probability, "
        "relationship strength scoring, key risk driver attributions, and a tailored retention playbook."
    )

    meta = load_model_metadata()
    model_metrics = meta.get('metrics', {})

    # Show model credentials
    with st.expander("ℹ️ Model Architecture & Benchmark Metrics", expanded=False):
        c_m1, c_m2, c_m3, c_m4 = st.columns(4)
        c_m1.metric("Model Architecture", "Random Forest (200 Trees)")
        c_m2.metric("Test ROC-AUC", f"{model_metrics.get('roc_auc', 0.8636):.4f}")
        c_m3.metric("5-Fold CV AUC", f"{model_metrics.get('cv_mean_roc_auc', 0.8581):.4f}")
        c_m4.metric("Test Accuracy", f"{model_metrics.get('accuracy', 0.8510) * 100:.1f}%")

    # --- CUSTOMER INPUT FORM ---
    with st.form("risk_prediction_form"):
        col1, col2 = st.columns(2)

        with col1:
            st.markdown("##### 👤 Customer Demographics & Tenancy")
            credit_score = st.number_input("Credit Score", min_value=300, max_value=850, value=650, step=10)
            geography = st.selectbox("Geography", ["France", "Germany", "Spain"], index=0)
            gender = st.selectbox("Gender", ["Female", "Male"], index=0)
            age = st.slider("Customer Age", min_value=18, max_value=95, value=42)
            tenure = st.slider("Tenure with Bank (Years)", min_value=0, max_value=10, value=5)

        with col2:
            st.markdown("##### 💳 Financial Commitment & Engagement")
            balance = st.number_input("Account Balance ($)", min_value=0.0, max_value=300000.0, value=85000.0, step=5000.0)
            num_products = st.selectbox(
                "Number of Bank Products Held",
                [1, 2, 3, 4],
                index=0,
                help="1=Single product, 2=Optimal depth, 3-4=Over-bundled risk"
            )
            has_cr_card = st.selectbox("Has Active Credit Card?", [1, 0], format_func=lambda v: "Yes (1)" if v == 1 else "No (0)", index=0)
            is_active = st.selectbox("Is Active Member?", [1, 0], format_func=lambda v: "Yes (Active)" if v == 1 else "No (Inactive)", index=1)
            salary = st.number_input("Estimated Annual Salary ($)", min_value=0.0, max_value=250000.0, value=75000.0, step=5000.0)

        st.markdown("##### 🎚️ Decision Sensitivity Threshold")
        threshold = st.slider(
            "Classification Sensitivity Threshold",
            min_value=0.10,
            max_value=0.90,
            value=0.35,
            step=0.05,
            help="Threshold for triggering proactive retention intervention. Lower thresholds (0.35) catch more at-risk accounts (higher recall)."
        )

        submit_button = st.form_submit_button("🔍 Calculate Real-Time Churn Risk", use_container_width=True)

    # --- INFERENCE EXECUTION & RESULTS DISPLAY ---
    if submit_button:
        customer_dict = {
            'CreditScore': credit_score,
            'Geography': geography,
            'Gender': gender,
            'Age': age,
            'Tenure': tenure,
            'Balance': balance,
            'NumOfProducts': num_products,
            'HasCrCard': has_cr_card,
            'IsActiveMember': is_active,
            'EstimatedSalary': salary
        }

        # Safe feature alignment
        X_input = prepare_customer_features(customer_dict)

        # Predict
        probs, preds, tiers = predict_churn_with_threshold(model, X_input, threshold=threshold)
        churn_prob = probs[0] * 100.0
        predicted_exited = preds[0]
        risk_tier = tiers[0]
        rsi_score = float(X_input['RSI'].values[0])

        st.markdown("---")
        st.subheader("📊 Diagnostic Assessment Results")

        # Top Metric Cards
        col_res1, col_res2, col_res3 = st.columns(3)

        with col_res1:
            st.metric(
                label="Predicted Churn Probability",
                value=f"{churn_prob:.1f}%",
                delta="Flight Risk Alert" if predicted_exited == 1 else "Within Retained Band",
                delta_color="inverse" if predicted_exited == 1 else "normal"
            )

        with col_res2:
            st.metric(
                label="Relationship Strength Index",
                value=f"{rsi_score:.1f}/100",
                delta="Sticky Relationship" if rsi_score >= 70 else ("Vulnerable" if rsi_score >= 45 else "Severely Fragile"),
                delta_color="normal" if rsi_score >= 70 else "inverse"
            )

        with col_res3:
            badge_colors = {
                "Low Risk": "green",
                "Moderate Risk": "blue",
                "Elevated Risk": "orange",
                "Critical Risk": "red"
            }
            st.metric(
                label="Risk Tier Classification",
                value=risk_tier,
                delta=f"Threshold: {threshold:.2f}",
                delta_color="off"
            )

        # Plotly Gauge Meter
        if HAS_PLOTLY:
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=churn_prob,
                domain={'x': [0, 1], 'y': [0, 1]},
                title={'text': "Customer Flight Risk Probability Meter", 'font': {'size': 20}},
                number={'suffix': "%", 'font': {'size': 28}},
                gauge={
                    'axis': {'range': [0, 100], 'tickwidth': 1, 'tickcolor': "darkblue"},
                    'bar': {'color': "#1A237E", 'thickness': 0.25},
                    'bgcolor': "white",
                    'borderwidth': 2,
                    'bordercolor': "gray",
                    'steps': [
                        {'range': [0, 25], 'color': '#C8E6C9'},
                        {'range': [25, 50], 'color': '#FFF59D'},
                        {'range': [50, 75], 'color': '#FFE082'},
                        {'range': [75, 100], 'color': '#FFCDD2'}
                    ],
                    'threshold': {
                        'line': {'color': "red", 'width': 4},
                        'thickness': 0.8,
                        'value': threshold * 100.0
                    }
                }
            ))
            fig_gauge.update_layout(height=280, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_gauge, use_container_width=True)

        # Behavioral Driver Explainability
        st.markdown("#### 🔍 Primary Behavioral Churn Drivers")
        drivers = explain_prediction(customer_dict, churn_prob / 100.0)

        if drivers:
            for d in drivers:
                if "(+)" in d['impact']:
                    st.error(f"🔴 **{d['factor']}** [{d['impact']}]: {d['detail']}")
                else:
                    st.success(f"🟢 **{d['factor']}** [{d['impact']}]: {d['detail']}")
        else:
            st.info("No extreme risk anomalies detected in customer profile.")

        # Actionable Retention Playbook
        st.markdown("#### 🛡️ Prescriptive Retention Intervention Playbook")
        action = recommend_retention_action(customer_dict, churn_prob / 100.0)

        st.warning(f"**Action Urgency:** {action['urgency']} | **Strategy:** {action['strategy']}")
        for act in action['actions']:
            st.markdown(f"- ✅ {act}")