"""
high_value_detector_tab.py
==========================
Core Module 3: High-Value Disengaged Customer Detector & Capital Flight Risk Monitor.
Identifies affluent customers who are disengaged, quantifies total deposit exposure,
detects salary-balance mismatches, and provides one-click CSV export for relationship managers.
"""

from datetime import datetime
import streamlit as st
import pandas as pd
import numpy as np

try:
    import plotly.express as px
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False


def render_high_value_detector_tab(df: pd.DataFrame):
    """Filters and displays high-value inactive customers vulnerable to silent capital flight."""

    st.markdown("### 💎 High-Value Disengaged Customer Detector")
    st.write(
        "Detect affluent customers who maintain substantial balances but show zero recent activity. "
        "These accounts represent the primary source of **silent capital flight** in retail banking."
    )

    if len(df) == 0:
        st.warning("⚠️ No customer records available for the current filter criteria.")
        return

    # --- FILTER CONTROLS ---
    with st.expander("⚙️ Detector Configuration & Thresholds", expanded=True):
        col_s1, col_s2, col_s3 = st.columns(3)

        with col_s1:
            min_balance = st.slider(
                "Minimum Account Balance ($)",
                min_value=25000,
                max_value=250000,
                value=80000,
                step=5000,
                help="Accounts with balances above this threshold represent priority deposit liabilities."
            )

        with col_s2:
            min_salary = st.slider(
                "Minimum Estimated Salary ($)",
                min_value=0,
                max_value=200000,
                value=0,
                step=10000,
                help="Filter by customer earning power."
            )

        with col_s3:
            activity_filter = st.selectbox(
                "Activity Filter",
                ["Inactive Only (IsActiveMember = 0)", "Active Only (IsActiveMember = 1)", "All Statuses"],
                index=0
            )

    # Filter logic
    filtered = df[(df['Balance'] >= min_balance) & (df['EstimatedSalary'] >= min_salary)]
    if activity_filter == "Inactive Only (IsActiveMember = 0)":
        filtered = filtered[filtered['IsActiveMember'] == 0]
    elif activity_filter == "Active Only (IsActiveMember = 1)":
        filtered = filtered[filtered['IsActiveMember'] == 1]

    # --- SUMMARY METRICS BANNER ---
    total_cust = len(filtered)
    total_balance = float(filtered['Balance'].sum()) if total_cust > 0 else 0.0
    avg_balance = float(filtered['Balance'].mean()) if total_cust > 0 else 0.0
    cohort_churn_rate = float(filtered['Exited'].mean() * 100) if total_cust > 0 else 0.0

    st.markdown("#### 🚨 Segment Capital Exposure")
    m1, m2, m3, m4 = st.columns(4)

    with m1:
        st.metric("🚨 At-Risk Customers", f"{total_cust:,}")
    with m2:
        st.metric("💰 Total Deposits at Risk", f"${total_balance / 1e6:.2f}M")
    with m3:
        st.metric("💼 Avg Balance per Customer", f"${avg_balance:,.0f}")
    with m4:
        st.metric("📉 Cohort Churn Rate", f"{cohort_churn_rate:.1f}%")

    st.markdown("---")

    # --- VISUALIZATION: SALARY VS BALANCE MISMATCH ---
    col_vis, col_geo = st.columns([1.3, 1])

    with col_vis:
        st.subheader("⚖️ Balance vs Estimated Salary Distribution")
        if HAS_PLOTLY and total_cust > 0:
            filtered_sample = filtered if len(filtered) <= 1500 else filtered.sample(1500, random_state=42)
            fig_scatter = px.scatter(
                filtered_sample,
                x='EstimatedSalary',
                y='Balance',
                color=filtered_sample['Exited'].map({0: 'Retained', 1: 'Churned'}),
                color_discrete_map={'Retained': '#2E7D32', 'Churned': '#D32F2F'},
                hover_data=['CreditScore', 'NumOfProducts', 'Age', 'Geography'],
                title=f"Balance vs Salary for Detected Segment (n={total_cust:,})",
                labels={'EstimatedSalary': 'Estimated Salary ($)', 'Balance': 'Account Balance ($)', 'color': 'Status'}
            )
            fig_scatter.update_layout(legend_title="Outcome")
            st.plotly_chart(fig_scatter, use_container_width=True)

    with col_geo:
        st.subheader("🗺️ Regional Deposit Concentration")
        if total_cust > 0:
            geo_sum = filtered.groupby('Geography')['Balance'].agg(
                Customers='count',
                Total_Deposits=lambda s: s.sum() / 1e6,
                Churn_Rate=lambda s: round(filtered.loc[s.index, 'Exited'].mean() * 100, 1)
            ).reset_index()

            if HAS_PLOTLY:
                fig_geo = px.pie(
                    geo_sum,
                    names='Geography',
                    values='Total_Deposits',
                    title="Share of Deposits at Risk by Geography",
                    color_discrete_sequence=px.colors.sequential.RdBu
                )
                st.plotly_chart(fig_geo, use_container_width=True)

    # --- AT-RISK CUSTOMER TABLE & EXPORT ---
    st.markdown("---")
    st.subheader(f"📋 Priority Account List (Balance ≥ ${min_balance:,})")

    candidate_cols = [
        'CustomerId', 'Surname', 'CreditScore', 'Geography', 'Gender',
        'Age', 'Tenure', 'Balance', 'NumOfProducts', 'IsActiveMember',
        'EstimatedSalary', 'RSI', 'Exited'
    ]
    display_cols = [c for c in candidate_cols if c in filtered.columns]

    sorted_df = filtered[display_cols].sort_values(by='Balance', ascending=False)

    # Format table for display
    st.dataframe(
        sorted_df.style.format({
            'Balance': '${:,.2f}',
            'EstimatedSalary': '${:,.2f}',
            'CreditScore': '{:.0f}',
            'RSI': '{:.1f}'
        }),
        use_container_width=True,
        height=350
    )

    # One-Click CSV Export Button
    csv_data = sorted_df.to_csv(index=False).encode('utf-8')
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    st.download_button(
        label="📥 Download At-Risk Customer List (CSV)",
        data=csv_data,
        file_name=f"bank_at_risk_high_value_customers_{timestamp}.csv",
        mime="text/csv",
        help="Export full customer cohort details for Private Wealth Managers and CRM outreach campaigns."
    )