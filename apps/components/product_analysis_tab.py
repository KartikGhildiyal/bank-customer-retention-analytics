"""
product_analysis_tab.py
=======================
Core Module 2: Product Utilization & Depth Impact Analysis.
Empirically demonstrates:
1. The "2-Product Sweet Spot" (7.6% churn vs 27.7% single-product).
2. The "Over-Bundling Anomaly" (82.7% churn for 3 products, 100% for 4 products).
3. Activity x Product Depth interaction matrix.
4. Prescriptive cross-sell and bundling framework.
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


def render_product_analysis_tab(df: pd.DataFrame):
    """Renders product usage analytics and stickiness patterns."""

    st.markdown("### 📦 Product Utilization Depth & Retention Impact")
    st.write(
        "Investigating how relationship breadth (number of banking products held) and engagement "
        "interact to drive customer retention or catalyze churn."
    )

    if len(df) == 0:
        st.warning("⚠️ No customers match the selected filter criteria.")
        return

    # Product Statistics Aggregation
    product_stats = df.groupby('NumOfProducts')['Exited'].agg(
        Total='count',
        Churned='sum',
        Churn_Rate='mean'
    ).reset_index()

    product_stats['Retained'] = product_stats['Total'] - product_stats['Churned']
    product_stats['Churn_Rate_Pct'] = (product_stats['Churn_Rate'] * 100).round(1)
    product_stats['Retention_Rate_Pct'] = (100.0 - product_stats['Churn_Rate_Pct']).round(1)

    # --- TOP CALLOUT: THE 2-PRODUCT SWEET SPOT ---
    p1_churn = product_stats.loc[product_stats['NumOfProducts'] == 1, 'Churn_Rate_Pct'].values[0] if (product_stats['NumOfProducts'] == 1).any() else 0
    p2_churn = product_stats.loc[product_stats['NumOfProducts'] == 2, 'Churn_Rate_Pct'].values[0] if (product_stats['NumOfProducts'] == 2).any() else 0
    p3_churn = product_stats.loc[product_stats['NumOfProducts'] == 3, 'Churn_Rate_Pct'].values[0] if (product_stats['NumOfProducts'] == 3).any() else 0
    p4_churn = product_stats.loc[product_stats['NumOfProducts'] == 4, 'Churn_Rate_Pct'].values[0] if (product_stats['NumOfProducts'] == 4).any() else 0

    col_m1, col_m2, col_m3, col_m4 = st.columns(4)
    with col_m1:
        st.metric("1 Product (Single)", f"{p1_churn:.1f}% Churn", "High Vulnerability", delta_color="inverse")
    with col_m2:
        st.metric("2 Products (Sweet Spot)", f"{p2_churn:.1f}% Churn", "⭐ Optimal Stickiness", delta_color="normal")
    with col_m3:
        st.metric("3 Products (Over-Bundled)", f"{p3_churn:.1f}% Churn", "🚨 Critical Risk", delta_color="inverse")
    with col_m4:
        st.metric("4 Products (Over-Bundled)", f"{p4_churn:.1f}% Churn", "💥 Extreme Attrition", delta_color="inverse")

    st.markdown("---")

    # --- ROW 1 CHARTS ---
    col_chart1, col_chart2 = st.columns(2)

    with col_chart1:
        st.subheader("📊 Churn Rate (%) by Product Count")
        if HAS_PLOTLY:
            fig1 = px.bar(
                product_stats,
                x='NumOfProducts',
                y='Churn_Rate_Pct',
                text=product_stats.apply(lambda r: f"{r['Churn_Rate_Pct']:.1f}%<br>(n={r['Total']:,})", axis=1),
                labels={'NumOfProducts': 'Number of Bank Products', 'Churn_Rate_Pct': 'Churn Rate (%)'},
                color='Churn_Rate_Pct',
                color_continuous_scale=['#2E7D32', '#FBC02D', '#D32F2F', '#7F0000'],
                title="Product Depth vs Churn Rate Risk Curve"
            )
            fig1.update_traces(textposition='outside')
            fig1.update_layout(yaxis_title="Churn Rate (%)", xaxis_title="Products Held", coloraxis_showscale=False)
            st.plotly_chart(fig1, use_container_width=True)
        else:
            st.bar_chart(product_stats.set_index('NumOfProducts')['Churn_Rate_Pct'])

    with col_chart2:
        st.subheader("👥 Customer Volume vs Retention Distribution")
        if HAS_PLOTLY:
            fig2 = go.Figure(data=[
                go.Bar(name='Retained', x=product_stats['NumOfProducts'], y=product_stats['Retained'], marker_color='#2E7D32'),
                go.Bar(name='Churned', x=product_stats['NumOfProducts'], y=product_stats['Churned'], marker_color='#D32F2F')
            ])
            fig2.update_layout(
                barmode='stack',
                title="Customer Portfolio Volume Breakdown by Products",
                xaxis_title="Number of Products",
                yaxis_title="Customer Headcount"
            )
            st.plotly_chart(fig2, use_container_width=True)

    # --- ROW 2: Cross Tabulation Matrix (Products x Activity) ---
    st.subheader("🧬 Product Depth × Activity Interaction Matrix")
    st.write(
        "Demonstrates how behavioral activity modifies product stickiness. "
        "Notice that **2 Products + Active Member** produces the ultimate loyal customer cohort (**5.5% churn**)."
    )

    interaction = df.groupby(['NumOfProducts', 'IsActiveMember'])['Exited'].agg(
        Total='count',
        Churn_Rate=lambda s: round(s.mean() * 100, 1)
    ).reset_index()

    interaction['Activity'] = interaction['IsActiveMember'].map({0: 'Inactive (0)', 1: 'Active (1)'})

    col_heat, col_table = st.columns([1.2, 1])

    with col_heat:
        if HAS_PLOTLY:
            heat_pivot = interaction.pivot(index='NumOfProducts', columns='Activity', values='Churn_Rate')
            fig_heat = px.imshow(
                heat_pivot,
                text_auto=True,
                labels=dict(x="Activity Status", y="Product Count", color="Churn %"),
                x=['Inactive (0)', 'Active (1)'],
                y=heat_pivot.index,
                color_continuous_scale='Reds',
                title="Churn Rate (%) Heatmap: Products vs Activity"
            )
            st.plotly_chart(fig_heat, use_container_width=True)

    with col_table:
        st.markdown("**Interaction Data Table**")
        piv_display = interaction.pivot(index='NumOfProducts', columns='Activity', values='Churn_Rate')
        piv_display.columns = ['Inactive Churn (%)', 'Active Churn (%)']
        piv_display['Delta (Risk Reduction)'] = (piv_display['Inactive Churn (%)'] - piv_display['Active Churn (%)']).round(1)
        st.dataframe(piv_display, use_container_width=True)

    # --- STRATEGIC TAKEAWAYS BOX ---
    st.markdown("---")
    st.subheader("💡 Strategic Product Bundling Insights & Recommendations")

    st.markdown("""
    1. **The 2-Product Sweet Spot (Core Finding):**
       - Holding 2 products reduces customer churn to just **7.58%**, representing a **72.6% reduction** compared to single-product holders (**27.7%**).
       - *Recommendation:* Launch targeted campaigns offering a complimentary savings or investment account to single-product account holders.
    2. **The Multi-Product Hazard (3+ Products):**
       - Churn escalates to **82.7% for 3 products** and **100% for 4 products**.
       - *Root Cause Analysis:* In retail banking, 3+ product relationships frequently suffer from fee stacking, administrative complexity, forced bundle dissatisfaction, or account abandonment during mortgage refinancing.
       - *Recommendation:* Audit fee structures on multi-product accounts, eliminate redundant maintenance charges, and consolidate accounts into simplified packages.
    3. **Activity Amplifies Stickiness:**
       - Active 2-product customers exhibit an outstanding **94.5% retention rate** (only 5.5% churn). Product depth without active digital usage is insufficient.
    """)