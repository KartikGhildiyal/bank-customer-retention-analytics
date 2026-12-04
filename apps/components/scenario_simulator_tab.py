"""
scenario_simulator_tab.py
=========================
Core Module 5: Portfolio Retention Scenario Simulator & Financial Impact Calculator.
Simulates executive what-if interventions:
- Re-engaging inactive high-balance accounts.
- Cross-selling single-product customers into the optimal 2-product sweet spot.
Calculates preserved deposit capital, retained customer volume, and net interest income (NII) impact.
"""

import streamlit as st
import pandas as pd
import numpy as np

try:
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


def render_scenario_simulator_tab(df: pd.DataFrame):
    """Renders the executive retention scenario simulator."""

    st.markdown("### 🎲 Executive Retention Strategy & ROI Simulator")
    st.write(
        "Simulate the financial and portfolio impact of targeted retention campaigns. "
        "Test what happens when the bank converts disengaged accounts into active digital users "
        "or cross-sells single-product customers into the 2-product sweet spot."
    )

    if len(df) == 0:
        st.warning("⚠️ No customer records available for simulation.")
        return

    # Baseline calculations
    inactive_high_bal = df[(df['Balance'] >= 50000) & (df['IsActiveMember'] == 0)]
    single_prod_custs = df[df['NumOfProducts'] == 1]

    n_inactive_hb = len(inactive_high_bal)
    bal_inactive_hb = inactive_high_bal['Balance'].sum()

    n_single_prod = len(single_prod_custs)
    bal_single_prod = single_prod_custs['Balance'].sum()

    # --- SIMULATION PARAMETERS ---
    st.subheader("⚙️ Simulation Intervention Targets")
    col_sim1, col_sim2 = st.columns(2)

    with col_sim1:
        reengage_rate = st.slider(
            "Re-Engagement Rate for Inactive High-Balance Accounts (%)",
            min_value=0,
            max_value=60,
            value=20,
            step=5,
            help="Percentage of currently inactive high-balance customers successfully activated via relationship manager outreach."
        )

    with col_sim2:
        cross_sell_rate = st.slider(
            "Cross-Sell Conversion Rate: 1 Product ➔ 2 Products (%)",
            min_value=0,
            max_value=50,
            value=15,
            step=5,
            help="Percentage of single-product customers successfully upgraded to a companion savings/investment product."
        )

    # Financial Assumptions
    with st.expander("💼 Financial & Banking Assumptions", expanded=False):
        c_a1, c_a2 = st.columns(2)
        with c_a1:
            net_interest_margin = st.number_input("Net Interest Margin (NIM %)", min_value=0.5, max_value=6.0, value=2.5, step=0.1) / 100.0
        with c_a2:
            cost_per_outreach = st.number_input("Cost per Retention Intervention ($)", min_value=10.0, max_value=500.0, value=75.0, step=5.0)

    # --- SIMULATION IMPACT CALCULATION ---
    # 1. High-Balance Re-engagement Impact:
    # Churn drops from 31.4% (inactive HB) to 16.9% (active HB) -> delta = 14.5%
    hb_converted_count = int(n_inactive_hb * (reengage_rate / 100.0))
    hb_churn_reduction_delta = 0.314 - 0.169  # 14.5%
    hb_customers_saved = int(hb_converted_count * hb_churn_reduction_delta)
    avg_hb_balance = (bal_inactive_hb / n_inactive_hb) if n_inactive_hb > 0 else 0
    deposits_saved_hb = hb_customers_saved * avg_hb_balance

    # 2. Cross-Sell Impact:
    # Churn drops from 27.7% (1 product) to 7.6% (2 products) -> delta = 20.1%
    sp_converted_count = int(n_single_prod * (cross_sell_rate / 100.0))
    sp_churn_reduction_delta = 0.277 - 0.076  # 20.1%
    sp_customers_saved = int(sp_converted_count * sp_churn_reduction_delta)
    avg_sp_balance = (bal_single_prod / n_single_prod) if n_single_prod > 0 else 0
    deposits_saved_sp = sp_customers_saved * avg_sp_balance

    # Combined Impact
    total_customers_saved = hb_customers_saved + sp_customers_saved
    total_deposits_preserved = deposits_saved_hb + deposits_saved_sp
    nii_preserved = total_deposits_preserved * net_interest_margin

    total_campaign_cost = (hb_converted_count + sp_converted_count) * cost_per_outreach
    net_economic_benefit = nii_preserved - total_campaign_cost
    roi = (net_economic_benefit / total_campaign_cost * 100.0) if total_campaign_cost > 0 else 0.0

    st.markdown("---")
    st.subheader("📈 Projected Economic Return & Capital Preservation")

    r1, r2, r3, r4 = st.columns(4)
    with r1:
        st.metric("👥 Customers Saved from Churn", f"{total_customers_saved:,}", f"+{hb_customers_saved} HB / +{sp_customers_saved} SP")
    with r2:
        st.metric("💰 Preserved Deposits", f"${total_deposits_preserved / 1e6:.2f}M", "Capital Flight Avoided")
    with r3:
        st.metric("📊 Annual NII Preserved", f"${nii_preserved / 1e6:.2f}M", f"@ {net_interest_margin*100:.1f}% NIM")
    with r4:
        st.metric("🚀 Projected Campaign ROI", f"{roi:.0f}%", f"Cost: ${total_campaign_cost/1e3:.0f}K")

    # Visual Comparison Chart
    if HAS_PLOTLY:
        st.subheader("📊 Portfolio Churn Headcount: Baseline vs Projected")
        baseline_churn_count = int(df['Exited'].sum())
        projected_churn_count = max(0, baseline_churn_count - total_customers_saved)

        fig_sim = go.Figure(data=[
            go.Bar(
                name='Customer Churn Volume',
                x=['Status Quo (Baseline)', 'Post-Intervention Scenario'],
                y=[baseline_churn_count, projected_churn_count],
                text=[f"{baseline_churn_count:,} Churned", f"{projected_churn_count:,} Churned<br>(-{total_customers_saved:,} saved)"],
                textposition='auto',
                marker_color=['#D32F2F', '#2E7D32']
            )
        ])
        fig_sim.update_layout(
            yaxis_title="Annual Churned Customers",
            title="Projected Reduction in Customer Attrition",
            height=350
        )
        st.plotly_chart(fig_sim, use_container_width=True)

    st.success(
        f"🎯 **Executive Takeaway:** Re-engaging **{reengage_rate}%** of inactive high-balance accounts and upgrading "
        f"**{cross_sell_rate}%** of single-product customers preserves **${total_deposits_preserved / 1e6:.2f}M** in retail deposits "
        f"and generates **${nii_preserved / 1e6:.2f}M** in annual recurring net interest margin!"
    )
