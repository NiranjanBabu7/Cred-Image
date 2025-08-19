import pandas as pd
import numpy as np
from typing import Tuple, List
from sklearn.ensemble import RandomForestRegressor
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.metrics import r2_score, mean_absolute_error
import shap

def train_model(features_df: pd.DataFrame) -> Tuple[RandomForestRegressor, StandardScaler, List[str], np.ndarray]:
    features = [c for c in features_df.columns if c not in ["date","ticker","credit_score_target"]]
    X = features_df[features].values
    y = features_df["credit_score_target"].values

    scaler = StandardScaler()
    Xs = scaler.fit_transform(X)

    X_train, X_test, y_train, y_test = train_test_split(Xs, y, test_size=0.2, random_state=42)
    model = RandomForestRegressor(
        n_estimators=300, max_depth=8, random_state=42, n_jobs=-1
    )
    model.fit(X_train, y_train)

    # Simple metrics (printed to console)
    y_pred = model.predict(X_test)
    print(f"R2: {r2_score(y_test, y_pred):.3f} | MAE: {mean_absolute_error(y_test, y_pred):.3f}")

    # SHAP background (small sample for speed)
    bg_idx = np.random.choice(len(X_train), size=min(200, len(X_train)), replace=False)
    shap_bg = X_train[bg_idx]

    return model, scaler, features, shap_bg
