"""
Banking Fraud Analytics System - Interactive Streamlit Web App
Run locally:
    streamlit run app.py
"""

from pathlib import Path
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt

st.set_page_config(
    page_title="Banking Fraud Analytics System",
    page_icon="🛡️",
    layout="wide",
)

BASE_DIR = Path(__file__).resolve().parent
DATA_FILE = BASE_DIR / "outputs" / "fraud_predictions_for_powerbi.csv"

st.title("🛡️ Banking Fraud Analytics System")
st.caption("Interactive fraud detection dashboard built with Python, SQL, ML (SMOTE + Random Forest), and Streamlit.")

if not DATA_FILE.exists():
    st.warning(
        f"Data file not found at `{DATA_FILE}`.\n\n"
        "Please run `python src/fraud_analytics.py` first to generate `fraud_predictions_for_powerbi.csv`."
    )
    st.stop()

@st.cache_data
def load_data():
    return pd.read_csv(DATA_FILE)

df = load_data()

# Sidebar Filters
st.sidebar.header("Filters")
risk_options = sorted(df["Risk_Level"].dropna().unique().tolist())
selected_risk = st.sidebar.multiselect("Risk Level", risk_options, default=risk_options)

bin_options = sorted(df["Amount_Bin"].dropna().unique().tolist())
selected_bins = st.sidebar.multiselect("Amount Bin", bin_options, default=bin_options)

filtered = df[df["Risk_Level"].isin(selected_risk) & df["Amount_Bin"].isin(selected_bins)]

# Top KPI Cards
total_txns = len(filtered)
fraud_count = int(filtered["Class"].sum())
fraud_rate = (fraud_count / total_txns * 100) if total_txns > 0 else 0.0
amount_at_risk = filtered.loc[filtered["Class"] == 1, "Amount"].sum()

c1, c2, c3, c4 = st.columns(4)
c1.metric("Total Transactions", f"{total_txns:,}")
c2.metric("Fraud Rate", f"{fraud_rate:.4f}%")
c3.metric("Fraud Count", f"{fraud_count:,}")
c4.metric("Amount at Risk", f"{amount_at_risk:,.2f}")

st.divider()

# Middle Row Charts
col_left, col_right = st.columns([2, 1])

with col_left:
    st.subheader("Fraud by Hour of Day")
    hourly = filtered[filtered["Class"] == 1].groupby("Hour").size().reindex(range(24), fill_value=0)
    fig1, ax1 = plt.subplots(figsize=(8, 3.8))
    bars = ax1.bar(hourly.index, hourly.values, color="#1E3A8A")
    ax1.set_xlabel("Hour of Day")
    ax1.set_ylabel("Fraud Count")
    ax1.set_xticks(range(0, 24, 2))
    for bar in bars:
        h = bar.get_height()
        if h > 0:
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.1, f"{int(h)}", ha="center", va="bottom", fontsize=8)
    st.pyplot(fig1)
    plt.close(fig1)

with col_right:
    st.subheader("Risk Level Split")
    risk_counts = filtered["Risk_Level"].value_counts()
    color_map = {"Low": "#10B981", "Medium": "#F59E0B", "High": "#DC2626"}
    colors = [color_map.get(k, "#64748B") for k in risk_counts.index]
    fig2, ax2 = plt.subplots(figsize=(4.2, 3.8))
    ax2.pie(risk_counts.values, labels=risk_counts.index, colors=colors, autopct="%1.2f%%", wedgeprops=dict(width=0.45))
    st.pyplot(fig2)
    plt.close(fig2)

st.divider()

# Bottom Row: High-Risk Alerts Table & Amount Bin Bar Chart
b_left, b_right = st.columns([1.4, 1])

with b_left:
    st.subheader("High-Risk Fraud Alerts")
    alerts = filtered[filtered["Risk_Level"] == "High"].sort_values(
        by=["Fraud_Probability", "Amount"], ascending=False
    )[["Hour", "Amount", "Amount_Bin", "Fraud_Probability", "Risk_Level", "Class"]]
    st.dataframe(alerts, use_container_width=True, height=300)

with b_right:
    st.subheader("Fraud by Amount Bin")
    bin_fraud = filtered[filtered["Class"] == 1].groupby("Amount_Bin").size().sort_values()
    fig3, ax3 = plt.subplots(figsize=(6, 3.8))
    bars3 = ax3.barh(bin_fraud.index.astype(str), bin_fraud.values, color="#1E3A8A")
    ax3.set_xlabel("Fraud Count")
    for bar in bars3:
        w = bar.get_width()
        ax3.text(w + 0.3, bar.get_y() + bar.get_height() / 2, f"{int(w)}", va="center", fontsize=9)
    st.pyplot(fig3)
    plt.close(fig3)
