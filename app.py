import os
import requests
import streamlit as st
from dotenv import load_dotenv
import pandas as pd
import plotly.express as px

load_dotenv()
API_URL = os.getenv("API_URL", "http://localhost:8000")
DEFAULT_TICKERS = os.getenv("TICKERS", "AAPL,MSFT").split(",")

st.set_page_config(page_title="CREDiMAGE Dashboard", layout="wide")

st.title("CREDiMAGE — Real-Time Explainable Credit Intelligence")

with st.sidebar:
    st.header("Controls")
    tickers = st.multiselect("Tickers", DEFAULT_TICKERS, default=DEFAULT_TICKERS)
    lookback = st.slider("Lookback days (train)", min_value=60, max_value=365, value=180, step=15)
    st.markdown("---")
    oil_spike = st.slider("Scenario: Oil price spike (%)", -20, 100, 0, 5)
    supply_delay = st.slider("Scenario: Supply delay index (+)", 0, 5, 0, 1)
    st.markdown("---")
    if st.button("Train / Retrain Model"):
        with st.spinner("Training..."):
            r = requests.post(f"{API_URL}/train", json={"tickers": tickers, "lookback_days": lookback}, timeout=120)
            if r.status_code == 200:
                st.success("Training complete.")
                st.json(r.json())
            else:
                st.error(r.text)

col1, col2 = st.columns(2)

with col1:
    st.subheader("Latest Score")
    ticker = st.selectbox("Select ticker", tickers)
    if st.button("Get Score"):
        r = requests.get(f"{API_URL}/score/{ticker}", timeout=60)
        if r.status_code == 200:
            data = r.json()
            st.metric(label=f"{data['ticker']} (as of {data['date']})", value=data["score"])
        else:
            st.error(r.text)

with col2:
    st.subheader("Explainability")
    if st.button("Explain Latest Score"):
        r = requests.get(f"{API_URL}/explain/{ticker}", timeout=60)
        if r.status_code == 200:
            data = r.json()
            contribs = pd.DataFrame(data["contributions"])
            st.write(f"Score: **{data['score']}**")
            fig = px.bar(contribs.sort_values("contribution", ascending=True), 
                         x="contribution", y="feature", orientation="h",
                         title="Feature Contributions (SHAP-like)")
            st.plotly_chart(fig, use_container_width=True)
            st.dataframe(contribs, use_container_width=True)
        else:
            st.error(r.text)

st.markdown("---")
st.subheader("Scenario Simulation")
if st.button("Run Simulation"):
    payload = {"ticker": ticker, "oil_spike_pct": oil_spike, "supply_delay_index": supply_delay}
    r = requests.post(f"{API_URL}/simulate", json=payload, timeout=60)
    if r.status_code == 200:
        data = r.json()
        st.write(f"**Base score:** {data['base_score']} | **Simulated score:** {data['simulated_score']}")
        delta = data['simulated_score'] - data['base_score']
        st.metric("Δ Score (sim - base)", delta)
        st.json(data)
    else:
        st.error(r.text)

st.caption("Tip: Train once, then use Score/Explain/Simulate. Use .env NEWS_API_KEY for live headlines, otherwise demo headlines are used.")
