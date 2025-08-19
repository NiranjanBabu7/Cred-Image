import pandas as pd
import numpy as np
import joblib
from typing import Tuple, Dict
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
import shap

from backend.utils import MODEL_PATH, SCALER_PATH, FEATURES_PATH, SHAP_BG_PATH, load_feature_list

def model_exists() -> bool:
    return MODEL_PATH.exists() and SCALER_PATH.exists() and FEATURES_PATH.exists()

def load_artifacts():
    model = joblib.load(MODEL_PATH)
    scaler = joblib.load(SCALER_PATH)
    features = load_feature_list()
    shap_bg = joblib.load(SHAP_BG_PATH) if SHAP_BG_PATH.exists() else None
    return model, scaler, features, shap_bg

def save_artifacts(model, scaler, features, shap_bg=None):
    joblib.dump(model, MODEL_PATH)
    joblib.dump(scaler, SCALER_PATH)
    with open(FEATURES_PATH, "w") as f:
        f.write("\n".join(features))
    if shap_bg is not None:
        joblib.dump(shap_bg, SHAP_BG_PATH)

def predict_one(df_row: pd.Series, model, scaler, features) -> Tuple[float, pd.DataFrame]:
    x = df_row[features].astype(float).values.reshape(1, -1)
    x_scaled = scaler.transform(x)
    score = float(model.predict(x_scaled)[0])
    return score

def explain_one(df_row: pd.Series, model, scaler, features, shap_bg=None) -> Tuple[float, pd.DataFrame]:
    x = df_row[features].astype(float).values.reshape(1, -1)
    x_scaled = scaler.transform(x)

    # Score
    score = float(model.predict(x_scaled)[0])

    # SHAP explain
    try:
        explainer = shap.TreeExplainer(model, data=shap_bg)
        sh_vals = explainer.shap_values(x_scaled)
        contrib = sh_vals[0] if isinstance(sh_vals, list) else sh_vals[0]
        df = pd.DataFrame({
            "feature": features,
            "value": x.ravel(),
            "contribution": contrib
        }).sort_values("contribution", ascending=False)
    except Exception:
        # Fallback: permutation-like simple contributions (not exact SHAP)
        base = float(np.mean(model.predict(scaler.transform(shap_bg))) if shap_bg is not None else score)
        contrib_list = []
        for i, feat in enumerate(features):
            x_pert = x_scaled.copy()
            x_pert[0, i] = 0.0
            perturb_pred = float(model.predict(x_pert)[0])
            contrib_list.append(base - perturb_pred)
        df = pd.DataFrame({"feature": features, "value": x.ravel(), "contribution": contrib_list}).sort_values("contribution", ascending=False)

    return score, df
