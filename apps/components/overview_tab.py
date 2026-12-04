"""
overview_tab.py
===============
Core Module 1: Top-level Executive KPI Scorecards and Behavioral Engagement Visualizations.
Implements the 5 core KPIs:
- Engagement Retention Ratio (ERR)
- Product Depth Index (PDI)
- High-Balance Disengagement Rate (HBDR)
- Credit Card Stickiness Score (CCSS)
- Relationship Strength Index (RSI)
"""

import streamlit as st
import pandas as pd
import numpy as np

try:
    import plotly.express as px
    import plotly.graph_objects as go
    HAS_PLOTLY = True
except ImportError:
    HAS_PLOTLY = False

from src.kpi_calculator import calculate_all_kpis


def render_overview_tab(df: pd.DataFrame):
    """Renders top-level KPIs and behavioral engagement visualizations."""

    st.markdown("### 📊 Executive Portfolio Overview & Behavioral KPIs")
    st.write(
        "Quantitative evaluation of customer retention through the lens of behavioral activity, "
        "relationship strength, and capital flight risk."
    )

    if len(df) == 0:
        st.warning("⚠️ No customers match the selected filter criteria. Please broaden your sidebar filters.")
        return

    # Calculate All 5 KPIs
    kpis = calculate_all_kpis(df)
    err = kpis['engagement_retention_ratio']
    pdi = kpis['product_depth_index']
    hbdr = kpis['high_balance_disengagement_rate']
    ccss = kpis['credit_card_stickiness_score']
    rsi = kpis['relationship_strength_index']

    # --- KPI SCORECARDS ROW ---
    st.markdown("#### 🎯 Core Banking Retention KPIs")
    c1, c2, c3, c4, c5 = st.columns(5)

    with c1:
        st.metric(
            label="Engagement Retention Ratio",
            value=f"{err['err_ratio']:.2f}x",
            delta=f"{err['relative_churn_multiplier']:.2f}x Inactive Churn",
            delta_color="inverse",
            help="Ratio of active customer retention (85.7%) to inactive customer retention (73.2%). Inactive customers churn at 1.88x the rate of active members."
        )

    with c2:
        st.metric(
            label="Product Depth Index",
            value=f"{pdi['pdi']:.2f}x",
            delta=f"-{pdi['churn_reduction_pct']:.1f}% Churn vs 1-Prod",
            delta_color="normal",
            help="Optimal 2-product depth achieves 92.4% retention vs 72.3% for single-product accounts (a 72.6% churn rate reduction)."
        )

    with c3:
        st.metric(
            label="High-Bal Disengagement",
            value=f"{hbdr['hbdr_pct']:.1f}%",
            delta=f"${hbdr['total_capital_at_risk'] / 1e6:.1f}M at Risk",
            delta_color="inverse",
            help=f"Proportion of accounts with balance >= $50K that are inactive ({hbdr['at_risk_count']:,} customers holding ${hbdr['total_capital_at_risk']:,.0f})."
        )

    with c4:
        st.metric(
            label="Card Stickiness Delta",
            value=f"+{ccss['ccss_pct_delta']:.2f}%",
            delta=f"Active: {ccss['active_card_churn_rate']:.1f}% vs {ccss['inactive_card_churn_rate']:.1f}%",
            delta_color="normal",
            help="Overall card possession delta is minimal (+0.63%), but active cardholders have 13.4% churn vs 27.3% for inactive cardholders."
        )

    with c5:
        st.metric(
            label="Avg Relationship Score",
            value=f"{rsi['mean_rsi']:.1f}/100",
            delta=f"{rsi['strong_pct']:.1f}% Core / Sticky",
            delta_color="normal",
            help=f"Portfolio mean RSI score (0-100). {rsi['strong_pct']:.1f}% Strong, {rsi['vulnerable_pct'] + rsi['critical_pct']:.1f}% At-Risk/Vulnerable."
        )

    st.markdown("---")

    # --- ROW 1 VISUALIZATIONS: Engagement & Geography ---
    col_left, col_right = st.columns(2)

    with col_left:
        st.subheader("⚡ Activity Status vs Customer Retention")
        act_summary = df.groupby(['IsActiveMember', 'Exited']).size().reset_index(name='Customers')
        act_summary['Activity'] = act_summary['IsActiveMember'].map({0: 'Inactive (0)', 1: 'Active (1)'})
        act_summary['Status'] = act_summary['Exited'].map({0: 'Retained', 1: 'Churned'})

        # Calculate percentages
        totals = act_summary.groupby('Activity')['Customers'].transform('sum')
        act_summary['Percentage'] = (act_summary['Customers'] / totals * 100).round(1)

        if HAS_PLOTLY:
            fig1 = px.bar(
                act_summary,
                x='Activity',
                y='Customers',
                color='Status',
                barmode='group',
                text=act_summary.apply(lambda r: f"{r['Customers']:,}<br>({r['Percentage']}%)", axis=1),
                color_discrete_map={'Retained': '#2E7D32', 'Churned': '#D32F2F'},
                title="Active vs Inactive Customer Churn Distribution"
            )
            fig1.update_traces(textposition='outside')
            fig1.update_layout(yaxis_title="Customer Count", xaxis_title="Member Activity", legend_title="Outcome")
            st.plotly_chart(fig1, use_container_width=True)
        else:
            piv = act_summary.pivot(index='Activity', columns='Status', values='Customers').fillna(0)
            st.bar_chart(piv)

    with col_right:
        st.subheader("🌍 Regional Churn Disparity (ECB Markets)")
        geo_stats = df.groupby('Geography')['Exited'].agg(
            Total='count',
            Churned='sum',
            Churn_Rate='mean'
        ).reset_index()
        geo_stats['Churn_Rate_Pct'] = (geo_stats['Churn_Rate'] * 100).round(1)
        geo_stats['Retained'] = geo_stats['Total'] - geo_stats['Churned']

        if HAS_PLOTLY:
            fig2 = px.bar(
                geo_stats,
                x='Geography',
                y='Churn_Rate_Pct',
                text=geo_stats['Churn_Rate_Pct'].apply(lambda v: f"{v:.1f}%"),
                color='Churn_Rate_Pct',
                color_continuous_scale='Reds',
                title="Churn Rate (%) Across European Markets"
            )
            fig2.update_traces(textposition='outside')
            fig2.update_layout(yaxis_title="Churn Rate (%)", xaxis_title="Country", coloraxis_showscale=False)
            st.plotly_chart(fig2, use_container_width=True)
        else:
            st.dataframe(geo_stats[['Geography', 'Total', 'Churned', 'Churn_Rate_Pct']])

    # --- ROW 2: Engagement Profiles & Relationship Tiers ---
    col_prof, col_age = st.columns(2)

    with col_prof:
        st.subheader("👥 Engagement Classification Profiles")
        if 'engagement_profile' in df.columns:
            prof_data = df.groupby('engagement_profile')['Exited'].agg(
                Count='count',
                Churn_Rate='mean'
            ).reset_index()
            prof_data['Churn_Rate_Pct'] = (prof_data['Churn_Rate'] * 100).round(1)

            if HAS_PLOTLY:
                fig3 = px.bar(
                    prof_data.sort_values(by='Churn_Rate_Pct', ascending=True),
                    y='engagement_profile',
                    x='Churn_Rate_Pct',
                    orientation='h',
                    text=prof_data.sort_values(by='Churn_Rate_Pct', ascending=True).apply(
                        lambda r: f"{r['Churn_Rate_Pct']:.1f}% (n={r['Count']:,})", axis=1
                    ),
                    color='Churn_Rate_Pct',
                    color_continuous_scale='RdYlGn_r',
                    title="Churn Propensity by Behavioral Engagement Profile"
                )
                fig3.update_traces(textposition='outside')
                fig3.update_layout(xaxis_title="Churn Rate (%)", yaxis_title="")
                st.plotly_chart(fig3, use_container_width=True)

    with col_age:
        st.subheader("📈 Age Cohort Churn Dynamics")
        if 'age_group' in df.columns:
            age_data = df.groupby('age_group')['Exited'].agg(
                Count='count',
                Churn_Rate='mean'
            ).reset_index()
            age_data['Churn_Rate_Pct'] = (age_data['Churn_Rate'] * 100).round(1)

            order_dict = {'Under 30': 0, '30-45': 1, '46-60': 2, 'Over 60': 3}
            age_data['rank'] = age_data['age_group'].map(order_dict)
            age_data = age_data.sort_values('rank')

            if HAS_PLOTLY:
                fig4 = px.line(
                    age_data,
                    x='age_group',
                    y='Churn_Rate_Pct',
                    markers=True,
                    text=age_data['Churn_Rate_Pct'].apply(lambda v: f"{v:.1f}%"),
                    title="Churn Probability Escalation Across Age Cohorts"
                )
                fig4.update_traces(textposition='top center', line_color='#E53935', line_width=3)
                fig4.update_layout(yaxis_title="Churn Rate (%)", xaxis_title="Age Bracket")
                st.plotly_chart(fig4, use_container_width=True)

    st.info(
        "💡 **Key Portfolio Takeaway:** Customer activity (`IsActiveMember`) cut churn risk nearly in half (14.3% vs 26.9%). "
        "However, geographic variance is profound: German customers churn at **32.4%** (more than double France and Spain), "
        "emphasizing that regional engagement playbooks must be tailored."
    )