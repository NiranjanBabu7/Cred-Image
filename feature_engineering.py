import pandas as pd
import numpy as np

# Very light rule-based sentiment to avoid heavy NLP downloads
NEG_WORDS = {"loss", "delay", "decline", "risk", "warn", "weak", "shortfall", "lawsuit", "default", "restructuring"}
POS_WORDS = {"growth", "beat", "strong", "robust", "profit", "record", "upgrade", "expansion", "surge", "improve"}

def _headline_sentiment(text: str) -> float:
    if not isinstance(text, str) or not text:
        return 0.0
    t = text.lower()
    pos = sum(1 for w in POS_WORDS if w in t)
    neg = sum(1 for w in NEG_WORDS if w in t)
    return float(pos - neg)

def _make_technicals(df: pd.DataFrame) -> pd.DataFrame:
    df = df.sort_values(["ticker", "date"]).copy()
    df["ret_1d"] = df.groupby("ticker")["Close"].pct_change()
    df["ret_5d"] = df.groupby("ticker")["Close"].pct_change(5)
    df["vol_10d"] = df.groupby("ticker")["Close"].rolling(10).std().reset_index(level=0, drop=True)
    df["ma_10"] = df.groupby("ticker")["Close"].rolling(10).mean().reset_index(level=0, drop=True)
    df["ma_30"] = df.groupby("ticker")["Close"].rolling(30).mean().reset_index(level=0, drop=True)
    df["ma_gap"] = (df["ma_10"] - df["ma_30"]) / df["ma_30"]
    df["liquidity"] = np.log1p(df["Volume"])
    return df

def _aggregate_news(news: pd.DataFrame) -> pd.DataFrame:
    if news.empty:
        return pd.DataFrame(columns=["date", "ticker", "sentiment", "neg_count", "pos_count"])
    news["sent"] = news["headline"].astype(str).map(_headline_sentiment)
    # Daily aggregate per ticker
    agg = news.groupby(["ticker", "date"]).agg(
        sentiment=("sent", "mean"),
        neg_count=("sent", lambda s: (s < 0).sum()),
        pos_count=("sent", lambda s: (s > 0).sum())
    ).reset_index()
    return agg

def build_features(market: pd.DataFrame, news: pd.DataFrame) -> pd.DataFrame:
    if market.empty:
        return pd.DataFrame()

    m = _make_technicals(market)

    n = _aggregate_news(news)
    # Join news (forward-fill for missing days)
    df = pd.merge(m, n, on=["ticker", "date"], how="left")
    df = df.sort_values(["ticker", "date"]).copy()
    for col in ["sentiment", "neg_count", "pos_count"]:
        df[col] = df.groupby("ticker")[col].apply(lambda s: s.fillna(method="ffill")).fillna(0.0)

    # Visual channel proxies (placeholders that you can replace with real alt-data)
    # Higher commodity_cost_proxy → higher risk; higher supply_delay_proxy → higher risk
    df["commodity_cost_proxy"] = (df["ret_5d"].rolling(5).mean().abs()).fillna(0.0)
    df["supply_delay_proxy"] = (df["vol_10d"].rolling(5).mean()).fillna(0.0)

    # Drop early NaNs from indicators
    df = df.dropna(subset=["ret_1d", "ret_5d", "vol_10d", "ma_10", "ma_30", "ma_gap"])

    # Construct a synthetic target for demo: lower risk → higher score (0-100)
    # Risk proxy = volatility + negative sentiment + proxies
    risk = (
        df["vol_10d"].fillna(0).rank(pct=True) * 0.5
        + (-df["sentiment"]).rank(pct=True) * 0.2
        + df["commodity_cost_proxy"].rank(pct=True) * 0.2
        + df["supply_delay_proxy"].rank(pct=True) * 0.1
    )
    score = (1.0 - risk).clip(0, 1) * 100.0
    df["credit_score_target"] = score

    # Final feature set
    feature_cols = [
        "ret_1d","ret_5d","vol_10d","ma_gap","liquidity",
        "sentiment","neg_count","pos_count",
        "commodity_cost_proxy","supply_delay_proxy"
    ]
    out = df[["date","ticker"] + feature_cols + ["credit_score_target"]].copy()
    # ensure types
    for c in feature_cols + ["credit_score_target"]:
        out[c] = out[c].astype(float)
    return out

