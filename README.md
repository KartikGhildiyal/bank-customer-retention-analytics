# bank-customer-retention-analytics
End-to-end data analytics and ML project evaluating bank customer churn through behavioral engagement, product utilization depth, and relationship strength. Includes interactive Streamlit dashboard and risk scoring.

# 🏦 Customer Engagement & Product Utilization Analytics for Retention Strategy

## 📌 Project Overview
Traditional bank retention strategies often fail because they rely heavily on customer demographics (age, gender, region) rather than **behavioral engagement**. High account balances or large salaries do not guarantee loyalty—customers frequently churn silently due to low activity, limited product adoption, and weak relationship depth.

This project evaluates customer churn from a **behavioral and relationship-strength perspective**. Using customer transaction and engagement data, it identifies key retention drivers, detects high-value disengaged customers, and provides an interactive ML-powered dashboard for retention strategy design.

## 🎯 Key Objectives
- **Behavioral Analysis:** Measure how activity (`IsActiveMember`) and product depth (`NumOfProducts`) correlate with churn (`Exited`).
- **At-Risk Premium Customer Identification:** Detect high-balance customers who are disengaged and vulnerable to silent churn.
- **Predictive Retention Scoring:** Build a Machine Learning model (XGBoost / Random Forest) to output real-time customer flight risk probabilities.
- **Interactive Analytics Dashboard:** Deliver a 4-module Streamlit application with custom filters, sliders, and CSV export capabilities.