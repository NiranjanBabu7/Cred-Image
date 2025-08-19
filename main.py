from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
import pandas as pd
from typing import List
from datetime import datetime

from backend.schemas import (
    TrainRequest, TrainResponse, ScoreResponse,
    ExplainResponse, ExplainItem, SimulateRequest, SimulateResponse
)
from backend.model import model_exists, load_artifacts, save_artifacts, predict_one, explain_one
from training.data_ingestion import fetch_market_data, fetch_news_data
from training.feature_engineering import build_features
from training.train_model import train_model

app = FastAPI(title="CREDiMAGE API", version="0.1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], allow_methods=["*"], allow_headers=["*"], allow_credentials=True
)

@app.get("/health")
def health():
    return {"status": "ok", "time": datetime.utcnow().isoformat()}

@app.post("/train", response_model=TrainResponse)
def train(req: TrainRequest):
    market = fetch_market_data(req.tickers, lookback_days=req.lookback_days)
    news = fetch_news_data(req.tickers)
    features_df = build_features(market, news)

    if features_df.empty:
        raise HTTPException(status_code=400, detail="No features built. Check tickers or data sources.")

    model, scaler, features, shap_bg = train_model(features_df)

    save_artifacts(model, scaler, features, shap_bg)
    return TrainResponse(status="trained", trained_on=req.tickers, n_samples=len(features_df), features=features)

@app.get("/score/{ticker}", response_model=ScoreResponse)
def score(ticker: str):
    if not model_exists():
        raise HTTPException(status_code=400, detail="Model not trained yet.")
    model, scaler, features, shap_bg = load_artifacts()
    market = fetch_market_data([ticker], lookback_days=60)
    news = fetch_news_data([ticker])
    df = build_features(market, news)
    df_t = df[df["ticker"] == ticker].sort_values("date")
    if df_t.empty:
        raise HTTPException(status_code=404, detail="No data for ticker.")
    row = df_t.iloc[-1]
    s = predict_one(row, model, scaler, features)
    return ScoreResponse(ticker=ticker, date=str(row["date"].date()), score=round(s, 2), features_used=features)

@app.get("/explain/{ticker}", response_model=ExplainResponse)
def explain(ticker: str):
    if not model_exists():
        raise HTTPException(status_code=400, detail="Model not trained yet.")
    model, scaler, features, shap_bg = load_artifacts()
    market = fetch_market_data([ticker], lookback_days=60)
    news = fetch_news_data([ticker])
    df = build_features(market, news)
    df_t = df[df["ticker"] == ticker].sort_values("date")
    if df_t.empty:
        raise HTTPException(status_code=404, detail="No data for ticker.")
    row = df_t.iloc[-1]
    s, expl_df = explain_one(row, model, scaler, features, shap_bg)
    items = [
        ExplainItem(feature=r.feature, value=float(r.value), contribution=float(r.contribution))
        for _, r in expl_df.iterrows()
    ]
    return ExplainResponse(ticker=ticker, date=str(row["date"].date()), score=round(s, 2), contributions=items)

@app.post("/simulate", response_model=SimulateResponse)
def simulate(sim: SimulateRequest):
    if not model_exists():
        raise HTTPException(status_code=400, detail="Model not trained yet.")
    model, scaler, features, shap_bg = load_artifacts()
    market = fetch_market_data([sim.ticker], lookback_days=60)
    news = fetch_news_data([sim.ticker])
    df = build_features(market, news)
    df_t = df[df["ticker"] == sim.ticker].sort_values("date")
    if df_t.empty:
        raise HTTPException(status_code=404, detail="No data for ticker.")
    row = df_t.iloc[-1].copy()

    # Base score
    base_score = round(predict_one(row, model, scaler, features), 2)

    # Simple scenario mapping: oil spike -> higher commodity_cost_proxy; supply delay -> higher supply_delay_proxy
    deltas = {}
    if "commodity_cost_proxy" in df.columns:
        delta = sim.oil_spike_pct * 0.01  # scale
        row["commodity_cost_proxy"] = float(row["commodity_cost_proxy"]) * (1.0 + delta)
        deltas["commodity_cost_proxy"] = round(delta, 4)
    if "supply_delay_proxy" in df.columns:
        delta = sim.supply_delay_index
        row["supply_delay_proxy"] = float(row["supply_delay_proxy"]) + delta
        deltas["supply_delay_proxy"] = round(delta, 4)

    sim_score = round(predict_one(row, model, scaler, features), 2)
    return SimulateResponse(ticker=sim.ticker, base_score=base_score, simulated_score=sim_score, deltas=deltas)
