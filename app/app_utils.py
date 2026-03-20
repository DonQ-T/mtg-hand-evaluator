"""Shared data loading utilities for the Streamlit app.

Loads pre-built data from CSV/pickle files without hitting external APIs.
"""

import json
import pickle
from pathlib import Path

import pandas as pd

PROJECT_ROOT = Path(__file__).resolve().parent.parent
MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
RAW_DIR = PROJECT_ROOT / "data" / "raw"


def load_game_data(expansion: str = "MKM") -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"game_data_{expansion}.csv")


def load_card_stats(expansion: str = "MKM", format_type: str = "PremierDraft") -> pd.DataFrame:
    return pd.read_csv(RAW_DIR / f"card_ratings_{expansion}_{format_type}.csv")


def load_card_meta(expansion: str = "MKM") -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"card_metadata_{expansion}.csv")


def load_features(expansion: str = "MKM") -> pd.DataFrame:
    return pd.read_csv(PROCESSED_DIR / f"features_{expansion}.csv")


def load_metrics() -> dict | None:
    path = MODELS_DIR / "metrics.json"
    if not path.exists():
        return None
    with open(path) as f:
        return json.load(f)


def load_models() -> dict:
    models = {}
    model_files = {
        "Logistic Regression": "logistic_regression.pkl",
        "Random Forest": "random_forest.pkl",
        "XGBoost": "xgboost.pkl",
        "Neural Network": "neural_net.pkl",
    }
    for name, filename in model_files.items():
        path = MODELS_DIR / filename
        if path.exists():
            with open(path, "rb") as f:
                models[name] = pickle.load(f)
    return models
