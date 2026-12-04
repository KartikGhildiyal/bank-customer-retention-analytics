"""
app.py
======
European Bank Customer Retention Analytics & Relationship Strategy Dashboard.
Main application orchestrator with global interactive sidebar filters,
executive KPI scorecards, behavioral product depth analysis, high-value disengagement monitor,
calibrated machine learning risk predictor, and portfolio ROI scenario simulator.
"""

import sys
from pathlib import Path
import importlib
import streamlit as st

# Ensure Python can locate project root and app directories
ROOT_DIR = Path(__file__).resolve().parent.parent
APP_DIR = Path(__file__).resolve().parent
for path in (str(ROOT_DIR), str(APP_DIR)):
    if path not in sys.path:
        sys.path.insert(0, path)

import src.data_loader
import src.model_utils
import src.feature_engineering
import src.kpi_calculator
importlib.reload(src.data_loader)
importlib.reload(src.model_utils)
importlib.reload(src.feature_engineering)
importlib.reload(src.kpi_calculator)

from src.data_loader import load_data, get_filtered_data
from src.model_utils import load_trained_model

# Import UI Components
try:
    from apps.components.overview_tab import render_overview_tab
    from apps.components.product_analysis_tab import render_product_analysis_tab
    from apps.components.high_value_detector_tab import render_high_value_detector_tab
    from apps.components.risk_scoring_tab import render_risk_scoring_tab
    from apps.components.scenario_simulator_tab import render_scenario_simulator_tab
except (ImportError, ModuleNotFoundError):
    from components.overview_tab import render_overview_tab
    from components.product_analysis_tab import render_product_analysis_tab
    from components.high_value_detector_tab import render_high_value_detector_tab
    from components.risk_scoring_tab import render_risk_scoring_tab
    from components.scenario_simulator_tab import render_scenario_simulator_tab

# Page Configuration
st.set_page_config(
    page_title="European Bank Retention Analytics",
    page_icon="🏦",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom Styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.2rem;
        font-weight: 700;
        color: #0D47A1;
        margin-bottom: 0.2rem;
    }
    .sub-header {
        font-size: 1.05rem;
        color: #546E7A;
        margin-bottom: 1.2rem;
    }
    div[data-testid="metric-container"] {
        background-color: #F8F9FA;
        border: 1px solid #E0E0E0;
        padding: 12px 16px;
        border-radius: 8px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)


# Load Resources
@st.cache_resource
def get_model():
    return load_trained_model()


@st.cache_data
def get_data():
    return load_data()


model = get_model()
df_full = get_data()

# --- SIDEBAR GLOBAL FILTERS ---
st.sidebar.image("https://img.icons8.com/color/96/bank-building.png", width=64)
st.sidebar.title("🏦 Portfolio Filter Engine")
st.sidebar.caption("Filter the entire analytics dashboard by demographic, financial, and behavioral cohorts.")

# Geography Filter
all_geos = sorted(df_full['Geography'].dropna().unique().tolist())
selected_geos = st.sidebar.multiselect("Geography / Market", all_geos, default=all_geos)

# Gender Filter
all_genders = sorted(df_full['Gender'].dropna().unique().tolist())
selected_genders = st.sidebar.multiselect("Gender", all_genders, default=all_genders)

# Age Slider
min_age, max_age = int(df_full['Age'].min()), int(df_full['Age'].max())
selected_age_range = st.sidebar.slider("Age Range", min_age, max_age, (min_age, max_age))

# Balance Slider
min_bal, max_bal = float(df_full['Balance'].min()), float(df_full['Balance'].max())
selected_bal_range = st.sidebar.slider("Account Balance Range ($)", min_bal, max_bal, (min_bal, max_bal), step=5000.0)

# Activity Status Filter
activity_choice = st.sidebar.radio("Activity Status", ["All Customers", "Active Members Only", "Inactive Members Only"])
if activity_choice == "Active Members Only":
    active_filter = [1]
elif activity_choice == "Inactive Members Only":
    active_filter = [0]
else:
    active_filter = [0, 1]

# Product Count Filter
prod_counts = sorted(df_full['NumOfProducts'].dropna().unique().tolist())
selected_prods = st.sidebar.multiselect("Number of Products", prod_counts, default=prod_counts)

# Apply Filters
df_filtered = get_filtered_data(
    df_full,
    countries=selected_geos,
    genders=selected_genders,
    age_range=selected_age_range,
    balance_range=selected_bal_range,
    is_active=active_filter,
    num_products=selected_prods
)

# Sidebar Filter Summary
st.sidebar.markdown("---")
st.sidebar.markdown(f"**Cohort Selected:** `{len(df_filtered):,}` of `{len(df_full):,}` accounts ({len(df_filtered)/len(df_full)*100:.1f}%)")
if st.sidebar.button("🔄 Reset All Filters", use_container_width=True):
    st.rerun()

st.sidebar.info("💡 *Project by Unified Mentor Internship & ECB Framework*")

# --- MAIN APP HEADER ---
st.markdown('<div class="main-header">🏦 European Bank Customer Engagement & Retention Analytics</div>', unsafe_allow_html=True)
st.markdown('<div class="sub-header">Executive Decision-Support Platform evaluating customer behavior, product depth, capital flight risks, and retention economics.</div>', unsafe_allow_html=True)

# Quick Cohort Summary Strip
q1, q2, q3, q4, q5 = st.columns(5)
total_cohort = len(df_filtered)
churn_cohort = (df_filtered['Exited'].mean() * 100) if total_cohort > 0 else 0.0
total_deposits = (df_filtered['Balance'].sum()) if total_cohort > 0 else 0.0
active_cohort = (df_filtered['IsActiveMember'].sum()) if total_cohort > 0 else 0
avg_rsi = (df_filtered['RSI'].mean()) if (total_cohort > 0 and 'RSI' in df_filtered.columns) else 0.0

q1.metric("Selected Customers", f"{total_cohort:,}")
q2.metric("Cohort Churn Rate", f"{churn_cohort:.1f}%")
q3.metric("Total Deposits", f"${total_deposits / 1e6:.1f}M")
q4.metric("Active Members", f"{active_cohort:,} ({(active_cohort/total_cohort*100) if total_cohort > 0 else 0:.1f}%)")
q5.metric("Avg RSI Score", f"{avg_rsi:.1f}/100")

st.markdown("---")

# --- NAVIGATION TABS ---
tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "📊 Executive Overview & KPIs",
    "📦 Product Utilization & Sweet Spot",
    "💎 High-Value Disengaged Detector",
    "🎯 Real-Time Churn Risk Predictor",
    "🎲 Portfolio Retention ROI Simulator"
])

with tab1:
    render_overview_tab(df_filtered)

with tab2:
    render_product_analysis_tab(df_filtered)

with tab3:
    render_high_value_detector_tab(df_filtered)

with tab4:
    render_risk_scoring_tab(model)

with tab5:
    render_scenario_simulator_tab(df_filtered)