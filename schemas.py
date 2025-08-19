from pydantic import BaseModel, Field
from typing import List, Dict, Optional

class TrainRequest(BaseModel):
    tickers: List[str] = Field(..., description="List of tickers to train on")
    lookback_days: int = 180

class TrainResponse(BaseModel):
    status: str
    trained_on: List[str]
    n_samples: int
    features: List[str]

class ScoreResponse(BaseModel):
    ticker: str
    date: str
    score: float
    features_used: List[str]

class ExplainItem(BaseModel):
    feature: str
    value: float
    contribution: float

class ExplainResponse(BaseModel):
    ticker: str
    date: str
    score: float
    contributions: List[ExplainItem]

class SimulateRequest(BaseModel):
    ticker: str
    oil_spike_pct: float = 0.0
    supply_delay_index: float = 0.0

class SimulateResponse(BaseModel):
    ticker: str
    base_score: float
    simulated_score: float
    deltas: Dict[str, float]
