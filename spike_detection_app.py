import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt

@st.cache_data
def load_data():
    site_month = pd.read_csv("outputs/rma_site_month_counts.csv")
    summary = pd.read_csv("outputs/rma_spike_sites_with_metadata.csv")

    site_month["month"] = pd.PeriodIndex(site_month["month"], freq="M").to_timestamp()
    return site_month, summary

site_month, summary = load_data()

st.title("RMA Spike Detection – Site Overview")

site_id = st.selectbox(
    "Select a site",
    options=summary["site_id"].sort_values().tolist()
)

st.write("Site metadata:")
st.write(summary[summary["site_id"] == site_id][[
    "region", "country", "site_type", "operator",
    "spike_months", "total_spike_rmas", "max_z_score"
]])

s = site_month[site_month["site_id"] == site_id]

fig, ax = plt.subplots()
ax.plot(s["month"], s["rma_count"], marker="o")
ax.set_title(f"Monthly RMA count – {site_id}")
ax.set_xlabel("Month")
ax.set_ylabel("RMA count")
fig.autofmt_xdate()

st.pyplot(fig)
