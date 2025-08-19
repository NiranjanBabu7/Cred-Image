import pandas as pd
import numpy as np
import yfinance as yf
import os
import requests
from datetime import datetime, timedelta
from dotenv import load_dotenv

load_dotenv()
NEWS_API_KEY = os.getenv("NEWS_API_KEY")

def fetch_market_data(tickers, lookback_days=180) -> pd.DataFrame:
    end = datetime.utcnow()
    start = end - timedelta(days=lookback_days + 30)  # buffer for indicators
    frames = []
    for t in tickers:
        try:
            df = yf.download(t, start=start, end=end, progress=False, auto_adjust=True)
            if df.empty: 
                continue
            df = df.reset_index().rename(columns={"Date": "date"})
            df["ticker"] = t
            frames.append(df[["date", "ticker", "Open", "High", "Low", "Close", "Volume"]])
        except Exception:
            continue
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()

def _demo_headlines(ticker):
    base = [
        f"{ticker} announces product update amid mixed market sentiment",
        f"{ticker} faces supply chain delays; analysts watch margin impact",
        f"{ticker} reports robust quarterly revenue; outlook cautious",
        f"Sector peers impact {ticker} as commodity prices rise",
        f"{ticker} signs strategic partnership to boost capacity"
    ]
    dates = pd.date_range(end=datetime.utcnow().date(), periods=len(base)).tolist()
    return pd.DataFrame({"date": dates, "ticker": ticker, "headline": base})

def fetch_news_data(tickers) -> pd.DataFrame:
    frames = []
    for t in tickers:
        if NEWS_API_KEY:
            try:
                url = ("https://newsapi.org/v2/everything?"
                       f"q={t}&language=en&pageSize=20&sortBy=publishedAt&apiKey={NEWS_API_KEY}")
                r = requests.get(url, timeout=10)
                if r.status_code == 200:
                    js = r.json()
                    arts = js.get("articles", [])
                    if arts:
                        df = pd.DataFrame([{
                            "date": pd.to_datetime(a["publishedAt"]).date(),
                            "ticker": t,
                            "headline": a["title"] or ""
                        } for a in arts])
                        frames.append(df)
                        continue
            except Exception:
                pass
        # Fallback to demo if API/key fails or returns empty
        frames.append(_demo_headlines(t))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
