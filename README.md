# 🏦 Customer Engagement & Product Utilization Analytics for Banking Retention Strategy
**End-to-End Behavioral Analytics, Key Performance Indicators, Calibrated Machine Learning, and Interactive Streamlit Decision-Support Platform**

[![Python Version](https://img.shields.io/badge/python-3.10%2B-blue.svg)](https://www.python.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-1.65%2B-FF4B4B.svg)](https://streamlit.io/)
[![Scikit-Learn](https://img.shields.io/badge/scikit--learn-1.6%2B-F7931E.svg)](https://scikit-learn.org/)
[![Plotly](https://img.shields.io/badge/Plotly-7.1%2B-3F4F75.svg)](https://plotly.com/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](https://opensource.org/licenses/MIT)

> **Internship Capstone Project** | Conducted under the **Unified Mentor** Data Analytics Internship Program, referencing **European Central Bank (ECB)** Retail Banking Stability Guidelines.

---

## 📌 Executive Summary & Problem Context
Traditional bank retention strategies often fail because they rely heavily on customer demographics (age, gender, region) or simplistic financial totals (account balance or declared salary). Financially strong customers frequently churn silently due to:
- **Low behavioral engagement** (lack of daily transactions, inactive digital logins)
- **Single-product account exposure** (lack of institutional stickiness)
- **Over-bundling friction** (fee stacking and complexity on multi-product accounts)

This project evaluates retail customer churn from a **behavioral and relationship-strength perspective**. Using an empirical dataset of 10,000 European retail banking accounts across France, Germany, and Spain, it:
1. Codifies **5 institutional Key Performance Indicators (KPIs)**.
2. Identifies the empirical **"2-Product Sweet Spot"** that reduces churn by **$72.6\%$**.
3. Monitors **$\$372.7$ million** in vulnerable capital held by disengaged affluent accounts.
4. Deploys a calibrated **Random Forest Classifier ($0.8636$ ROC-AUC)** for real-time customer risk scoring.
5. Delivers an interactive **5-module Streamlit decision-support dashboard** featuring dynamic filters, CSV export, and an executive ROI scenario simulator.

---

## 🏆 Key Empirical Findings

| Phenomenon | Empirical Metric | Strategic Business Implication |
| :--- | :---: | :--- |
| **The Inactivity Multiplier** | **$1.88\times$ Churn Risk** | Inactive accounts churn at $26.85\%$ vs. $14.27\%$ for active accounts. Active engagement cuts baseline attrition by nearly $50\%$. |
| **The 2-Product Sweet Spot** | **$7.58\%$ Churn Rate** | Customers holding exactly 2 products exhibit the highest retention ($92.4\%$), slashing churn by $72.6\%$ vs. single-product accounts ($27.71\%$). |
| **The Over-Bundling Crisis** | **$82.7\%$ & $100\%$ Churn** | Customers holding 3 or 4 products experience catastrophic churn due to fee friction, account abandonment, and forced cross-selling. |
| **Silent Capital Flight** | **$\$372.68$ Million at Risk** | $48.67\%$ of accounts with balances $\ge \$50,000$ are inactive, churning at an alarming $31.40\%$. |
| **The Credit Card Paradox** | **$+0.63\%$ Retention Delta** | Nominal credit card ownership provides negligible retention value unless paired with active digital utilization ($13.36\%$ vs $27.32\%$). |
| **German Market Fragility** | **$32.44\%$ Regional Churn** | Churn in Germany is double that of France ($16.15\%$) and Spain ($16.67\%$), combined with higher average balances. |

---

## 🎯 The 5 Core Banking Key Performance Indicators (KPIs)

```
1. Engagement Retention Ratio (ERR)
   Formula: (1 - Churn_Active) / (1 - Churn_Inactive)
   Result:  1.172x (Inactive customers churn at 1.88x the rate of active members)

2. Product Depth Index (PDI)
   Formula: (1 - Churn_2_Products) / (1 - Churn_1_Product)
   Result:  1.279x (+27.9% retention gain; 72.6% reduction in churn risk)

3. High-Balance Disengagement Rate (HBDR)
   Formula: Count(Balance >= $50K and Inactive) / Count(Balance >= $50K)
   Result:  48.67% (3,070 customers holding $372.68M in vulnerable deposits; 31.4% churn)

4. Credit Card Stickiness Score (CCSS)
   Formula: (Retention_Cardholders - Retention_Non_Cardholders) * 100
   Result:  +0.63% (Active cardholders: 13.36% churn vs Inactive cardholders: 27.32% churn)

5. Relationship Strength Index (RSI)
   Formula: Weighted composite score (0 - 100) combining Activity, Product Depth, Tenure, and Card Usage
   Result:  Portfolio Mean: 59.0/100 | Tier 1 (Core/Sticky): 33.0% | Tier 3 & 4 (At-Risk): 42.9%
```

---

## 🏗️ Repository Architecture

```
bank-customer-retention-analytics/
├── README.md                              # Showcase portfolio documentation
├── requirements.txt                       # Project dependencies
├── apps/                                  # Streamlit Interactive Web Application
│   ├── app.py                             # Main application orchestrator & sidebar filters
│   └── components/
│       ├── overview_tab.py                # Core Module 1: Executive KPI scorecards & cohort charts
│       ├── product_analysis_tab.py        # Core Module 2: The 2-Product Sweet Spot & bundling matrix
│       ├── high_value_detector_tab.py     # Core Module 3: Capital flight monitor & CSV export engine
│       ├── risk_scoring_tab.py            # Core Module 4: Real-time ML risk predictor & explainability
│       └── scenario_simulator_tab.py     # Core Module 5: Portfolio retention ROI simulator
├── src/                                   # Production Data Science & Analytics Modules
│   ├── data_loader.py                     # Cached data ingestion with automatic pipeline fallback
│   ├── feature_engineering.py             # Behavioral features, RSI composite score, profiles
│   ├── kpi_calculator.py                  # Vectorized mathematical KPI calculation engine
│   ├── model_utils.py                     # Safe inference, feature alignment, attribution, playbooks
│   └── train_model.py                     # Model training, 5-fold CV, and metadata generation
├── models/                                # Serialized ML Artifacts & Benchmark Metadata
│   ├── random_forest_model.joblib         # Calibrated Random Forest model (200 trees)
│   └── model_metadata.json                # Test metrics, feature names, and importance weights
├── data/
│   ├── raw/
│   │   └── European_Bank.csv              # Raw banking dataset (10,000 customer records)
│   └── processed/
│       ├── European_Bank_cleaned.csv      # Cleaned baseline dataset
│       └── bank_churn_features.csv        # Enriched behavioral feature store
├── docs/                                  # Formal Stakeholder Deliverables
│   ├── RESEARCH_PAPER.md                  # Comprehensive academic/industry research paper
│   └── EXECUTIVE_SUMMARY.md               # Policy briefing for ECB & Bank Board leadership
└── notebooks/                             # Exploratory Data Science Notebooks
    ├── 01_data_cleaning_and_validation.ipynb
    ├── 02_exploratory_data_analysis.ipynb
    ├── 03_feature_engineering_and_kpis.ipynb
    └── 04_machine_learning_modeling.ipynb
```

---

## ⚡ Quick Start & Installation

### 1. Clone the Repository
```bash
git clone https://github.com/your-username/bank-customer-retention-analytics.git
cd bank-customer-retention-analytics
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
# Alternatively, if using uv:
# uv pip install -r requirements.txt
```

### 3. Run the Feature Pipeline & Train the Model (Optional)
```bash
python3 src/feature_engineering.py
python3 src/train_model.py
```

### 4. Launch the Interactive Streamlit Dashboard
```bash
streamlit run apps/app.py
```
*Access the live dashboard locally at: `http://localhost:8501`*

---

## 🖥️ Streamlit Dashboard Modules Overview

### 1. 📊 Executive Overview & KPIs
- Instant KPI scorecards displaying **ERR**, **PDI**, **HBDR**, **CCSS**, and **RSI**.
- Interactive Plotly visualizations comparing churn by member activity, European sovereign markets, age cohorts, and engagement profiles.

### 2. 📦 Product Utilization & Sweet Spot
- Deep dive into the **2-Product Sweet Spot** (7.58% churn).
- Single vs. multi-product retention curves and customer volume distributions.
- Interactive **Product Depth × Member Activity** interaction matrix.
- Concrete recommendations on avoiding predatory multi-product bundling.

### 3. 💎 High-Value Disengaged Customer Detector
- Interactive dynamic sliders for Minimum Balance ($25K–$250K) and Salary.
- Real-time aggregation of **Total Capital at Risk** ($ Millions).
- Salary vs. Balance Mismatch scatter plot detecting secondary account pass-throughs vs. stagnant wealth accounts.
- Filterable customer table with one-click **CSV Download** for Private Wealth CRM outreach.

### 4. 🎯 Real-Time Churn Risk Predictor
- Customer profile input form (Demographics, Financials, Engagement metrics).
- Calibrated flight risk probability output and Relationship Strength Index score.
- Color-coded **Interactive Risk Gauge Meter** with dynamic decision threshold slider.
- **Explainable AI Attribution**: Highlights specific behavioral factors elevating or reducing risk.
- **Prescriptive 48-Hour Retention Playbook**: Generates immediate, tailored action steps for relationship managers.

### 5. 🎲 Portfolio Retention ROI Simulator
- Interactive what-if simulation testing campaigns to re-engage high-balance inactive accounts or upgrade single-product customers.
- Live economic impact calculations: preserved deposits, customer headcount saved, annual Net Interest Margin (NIM) preserved, and campaign ROI ($>1,500\%$).

---

## 🤖 Machine Learning Model Benchmarking

The predictive engine employs a regularized **Random Forest Classifier** with balanced subsampling trained across 16 behavioral, demographic, and financial features:

- **5-Fold Cross-Validation ROC-AUC:** `0.8581 ± 0.0085`
- **Held-Out Test ROC-AUC:** `0.8636`
- **Test Set Accuracy:** `85.10%`
- **Optimal Decision Threshold:** `0.55` (Configurable in UI down to `0.35` for high-recall early-warning alerts)
- **Top Feature Importances:**
  1. `Age` ($0.2883$)
  2. **`RSI` (Relationship Strength Index)** ($0.1621$) — *Validating our behavioral metric over raw financial balances!*
  3. `NumOfProducts` ($0.1165$)
  4. `Balance` ($0.0715$)

---

## 📄 Formal Deliverables

- 📑 **[Research Paper](docs/RESEARCH_PAPER.md):** Full academic & industry paper covering theoretical framing, empirical findings, KPI formulations, and macroeconomic implications.
- 🏛️ **[Executive Summary for Government Stakeholders](docs/EXECUTIVE_SUMMARY.md):** C-suite policy document tailored for central banking regulators (ECB) and bank boards on deposit stability and anti-dark pattern bundling governance.

---

## 📜 License & Acknowledgments
- Developed as part of the **Unified Mentor** Data Analytics & Machine Learning Internship.
- Theoretical and supervisory framing aligned with the **European Central Bank (ECB)** Retail Banking Stability Guidelines.
- Open-sourced under the [MIT License](LICENSE).