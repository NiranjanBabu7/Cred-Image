import os
from dotenv import load_dotenv
from pathlib import Path

load_dotenv()

DATA_DIR = Path(os.getenv("DATA_DIR", "./data")).resolve()
MODEL_DIR = Path(os.getenv("MODEL_DIR", "./data")).resolve()

DATA_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

MODEL_PATH = MODEL_DIR / "credit_model.joblib"
SCALER_PATH = MODEL_DIR / "scaler.joblib"
FEATURES_PATH = MODEL_DIR / "feature_list.txt"
SHAP_BG_PATH = MODEL_DIR / "shap_background.joblib"

def save_feature_list(feature_names):
    with open(FEATURES_PATH, "w") as f:
        f.write("\n".join(feature_names))

def load_feature_list():
    if not FEATURES_PATH.exists():
        return []
    return [ln.strip() for ln in open(FEATURES_PATH).read().splitlines() if ln.strip()]
