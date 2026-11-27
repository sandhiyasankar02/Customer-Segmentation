import streamlit as st
import pandas as pd
import plotly.express as px

# -------------------------------------------------
# Page Configuration
# -------------------------------------------------
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# -------------------------------------------------
# Load Data
# -------------------------------------------------
df = pd.read_csv("rfm_output.csv")
summary = pd.read_csv("cluster_summary.csv", index_col=0)
revenue = pd.read_csv("segment_revenue.csv", index_col=0)

# -------------------------------------------------
# Title
# -------------------------------------------------
st.title("🛍 Customer Segmentation Dashboard")

st.markdown("""
### RFM Analysis & K-Means Clustering

This dashboard analyzes customer purchasing behavior using **Recency, Frequency, and Monetary (RFM)** analysis combined with **K-Means Clustering** to identify meaningful customer segments for business decision-making.
""")

st.divider()

# -------------------------------------------------
# KPI Section
# -------------------------------------------------
st.subheader("📊 Key Performance Indicators")

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(df))

col2.metric(
    "Customer Segments",
    df["Segment"].nunique()
)

col3.metric(
    "Average Purchase Frequency",
    round(df["Frequency"].mean(),2)
)

col4.metric(
    "Total Revenue",
    f"${df['Monetary'].sum():,.2f}"
)

st.divider()

# -------------------------------------------------
# Segment Distribution
# -------------------------------------------------
st.subheader("📈 Customer Segment Distribution")

fig = px.pie(
    df,
    names="Segment",
    title="Customer Segments",
    hole=0.45
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# Revenue Contribution
# -------------------------------------------------
st.subheader("💰 Revenue Contribution by Segment")

fig = px.bar(
    revenue.reset_index(),
    x="Segment",
    y="Monetary",
    color="Segment",
    text_auto=".2s"
)

fig.update_layout(showlegend=False)

st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# Scatter Plot
# -------------------------------------------------
st.subheader("📍 Customer Segmentation")

fig = px.scatter(
    df,
    x="Frequency",
    y="Monetary",
    color="Segment",
    size="CustomerValue",
    hover_data=[
        "Recency",
        "AvgOrderValue"
    ],
    title="Frequency vs Monetary"
)

st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# Average Customer Metrics
# -------------------------------------------------
st.subheader("📊 Average Customer Metrics")

st.dataframe(
    summary.style.format({
        "Recency":"{:.2f}",
        "Frequency":"{:.2f}",
        "Monetary":"{:.2f}",
        "AvgOrderValue":"{:.2f}",
        "CustomerValue":"{:.2f}"
    }),
    use_container_width=True
)

# -------------------------------------------------
# Customer Segment Count
# -------------------------------------------------
st.subheader("👥 Customers in Each Segment")

segment_count = df["Segment"].value_counts()

fig = px.bar(
    segment_count,
    x=segment_count.index,
    y=segment_count.values,
    color=segment_count.index,
    labels={
        "x":"Segment",
        "y":"Customers"
    }
)

fig.update_layout(showlegend=False)

st.plotly_chart(fig, use_container_width=True)

# -------------------------------------------------
# Business Insights
# -------------------------------------------------
st.subheader("💡 Business Insights")

highest = (
    df.groupby("Segment")["Monetary"]
    .mean()
    .idxmax()
)

lowest = (
    df.groupby("Segment")["Monetary"]
    .mean()
    .idxmin()
)

most_customers = (
    df["Segment"]
    .value_counts()
    .idxmax()
)

st.success(f"🏆 Highest spending customers: **{highest}**")

st.info(f"👥 Largest customer group: **{most_customers}**")

st.warning(f"⚠ Lowest spending customers: **{lowest}**")

st.markdown("""
### Recommended Business Actions

- Reward **VIP Customers** with exclusive loyalty programs.
- Encourage **Regular Customers** through personalized offers.
- Convert **New Customers** into repeat buyers using welcome campaigns.
- Re-engage **At Risk Customers** with targeted discounts and promotions.
""")

st.divider()

# -------------------------------------------------
# Segmented Customer Data
# -------------------------------------------------
st.subheader("📋 Segmented Customer Data")

st.dataframe(
    df,
    use_container_width=True
)

# -------------------------------------------------
# Download Button
# -------------------------------------------------
st.download_button(
    label="⬇ Download Segmented Customer Data",
    data=df.to_csv(index=False),
    file_name="CustomerSegmentation.csv",
    mime="text/csv"
)

st.caption("Customer Segmentation Dashboard | RFM Analysis + K-Means Clustering")