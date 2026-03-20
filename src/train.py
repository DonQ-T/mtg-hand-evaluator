"""
Training pipeline for all MTG hand evaluation models.

Trains each model, evaluates on test set, saves artifacts and metrics.
"""

import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    roc_auc_score,
    accuracy_score,
    log_loss,
)

# Add project root to path
PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from data_loader import load_or_generate_game_data
from features import build_features, FEATURE_COLUMNS
from models import logistic, random_forest, xgboost_model, neural_net, embedding_model

MODELS_DIR = PROJECT_ROOT / "models"
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


def evaluate_model(y_true, y_pred_proba) -> dict:
    """Compute evaluation metrics."""
    y_pred = (y_pred_proba >= 0.5).astype(int)
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "auc": float(roc_auc_score(y_true, y_pred_proba)),
        "mae": float(mean_absolute_error(y_true, y_pred_proba)),
        "rmse": float(np.sqrt(mean_squared_error(y_true, y_pred_proba))),
        "log_loss": float(log_loss(y_true, y_pred_proba)),
    }


def train_all(expansion: str = "MKM", n_games: int = 50000):
    """Train all models and save results."""
    MODELS_DIR.mkdir(parents=True, exist_ok=True)

    # --- Load data ---
    print("=" * 60)
    print("PHASE 1: Loading data")
    print("=" * 60)
    game_data, card_stats, card_meta = load_or_generate_game_data(expansion, n_games=n_games)
    print(f"Game data: {game_data.shape}")
    print(f"Card stats: {card_stats.shape}")

    # --- Feature engineering ---
    print("\n" + "=" * 60)
    print("PHASE 2: Feature engineering")
    print("=" * 60)

    features_path = PROCESSED_DIR / f"features_{expansion}.csv"
    if features_path.exists():
        print(f"Loading cached features from {features_path}")
        feature_df = pd.read_csv(features_path)
    else:
        feature_df = build_features(game_data, card_stats, card_meta)
        feature_df.to_csv(features_path, index=False)
        print(f"Saved features to {features_path}")

    # --- Train/val/test split ---
    X = feature_df[FEATURE_COLUMNS].values
    y = feature_df["won"].values

    X_train_full, X_test, y_train_full, y_test = train_test_split(
        X, y, test_size=0.15, random_state=42, stratify=y
    )
    X_train, X_val, y_train, y_val = train_test_split(
        X_train_full, y_train_full, test_size=0.176, random_state=42, stratify=y_train_full
    )  # 0.176 of 0.85 ≈ 0.15 of total

    print(f"\nSplit sizes - Train: {len(X_train)}, Val: {len(X_val)}, Test: {len(X_test)}")

    # Also split raw game data for embedding model
    game_train_full, game_test = train_test_split(
        game_data, test_size=0.15, random_state=42, stratify=game_data["won"]
    )
    game_train, game_val = train_test_split(
        game_train_full, test_size=0.176, random_state=42, stratify=game_train_full["won"]
    )

    all_metrics = {}

    # --- Model 1: Logistic Regression ---
    print("\n" + "=" * 60)
    print("MODEL 1: Logistic Regression")
    print("=" * 60)
    lr_model = logistic.create_model()
    lr_model.fit(X_train, y_train)
    lr_proba = logistic.predict_proba(lr_model, X_test)
    lr_metrics = evaluate_model(y_test, lr_proba)
    lr_metrics["model_name"] = logistic.MODEL_NAME
    lr_metrics["description"] = logistic.MODEL_DESCRIPTION
    all_metrics["logistic_regression"] = lr_metrics
    print(f"  AUC: {lr_metrics['auc']:.4f} | Accuracy: {lr_metrics['accuracy']:.4f} | MAE: {lr_metrics['mae']:.4f}")

    with open(MODELS_DIR / "logistic_regression.pkl", "wb") as f:
        pickle.dump(lr_model, f)

    # Feature importance
    lr_importance = logistic.get_feature_importance(lr_model, FEATURE_COLUMNS)
    all_metrics["logistic_regression"]["feature_importance"] = lr_importance

    # --- Model 2: Random Forest ---
    print("\n" + "=" * 60)
    print("MODEL 2: Random Forest")
    print("=" * 60)
    rf_model = random_forest.create_model()
    rf_model.fit(X_train, y_train)
    rf_proba = random_forest.predict_proba(rf_model, X_test)
    rf_metrics = evaluate_model(y_test, rf_proba)
    rf_metrics["model_name"] = random_forest.MODEL_NAME
    rf_metrics["description"] = random_forest.MODEL_DESCRIPTION
    all_metrics["random_forest"] = rf_metrics
    print(f"  AUC: {rf_metrics['auc']:.4f} | Accuracy: {rf_metrics['accuracy']:.4f} | MAE: {rf_metrics['mae']:.4f}")

    with open(MODELS_DIR / "random_forest.pkl", "wb") as f:
        pickle.dump(rf_model, f)

    rf_importance = random_forest.get_feature_importance(rf_model, FEATURE_COLUMNS)
    all_metrics["random_forest"]["feature_importance"] = rf_importance

    # --- Model 3: XGBoost ---
    print("\n" + "=" * 60)
    print("MODEL 3: XGBoost")
    print("=" * 60)
    xgb_model = xgboost_model.create_model()
    xgb_model.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    xgb_proba = xgboost_model.predict_proba(xgb_model, X_test)
    xgb_metrics = evaluate_model(y_test, xgb_proba)
    xgb_metrics["model_name"] = xgboost_model.MODEL_NAME
    xgb_metrics["description"] = xgboost_model.MODEL_DESCRIPTION
    all_metrics["xgboost"] = xgb_metrics
    print(f"  AUC: {xgb_metrics['auc']:.4f} | Accuracy: {xgb_metrics['accuracy']:.4f} | MAE: {xgb_metrics['mae']:.4f}")

    with open(MODELS_DIR / "xgboost.pkl", "wb") as f:
        pickle.dump(xgb_model, f)

    xgb_importance = xgboost_model.get_feature_importance(xgb_model, FEATURE_COLUMNS)
    all_metrics["xgboost"]["feature_importance"] = xgb_importance

    # --- Model 4: Neural Network ---
    print("\n" + "=" * 60)
    print("MODEL 4: Neural Network (MLP)")
    print("=" * 60)
    nn_model = neural_net.create_model()
    nn_model.fit(X_train, y_train, X_val, y_val)
    nn_proba = neural_net.predict_proba(nn_model, X_test)
    nn_metrics = evaluate_model(y_test, nn_proba)
    nn_metrics["model_name"] = neural_net.MODEL_NAME
    nn_metrics["description"] = neural_net.MODEL_DESCRIPTION
    nn_metrics["training_history"] = nn_model.training_history
    all_metrics["neural_net"] = nn_metrics
    print(f"  AUC: {nn_metrics['auc']:.4f} | Accuracy: {nn_metrics['accuracy']:.4f} | MAE: {nn_metrics['mae']:.4f}")

    with open(MODELS_DIR / "neural_net.pkl", "wb") as f:
        pickle.dump(nn_model, f)

    nn_importance = neural_net.get_feature_importance(nn_model, FEATURE_COLUMNS)
    all_metrics["neural_net"]["feature_importance"] = {k: float(v) for k, v in nn_importance.items()}

    # --- Model 5: Card Embedding (stretch) ---
    print("\n" + "=" * 60)
    print("MODEL 5: Card Embedding Model (stretch)")
    print("=" * 60)

    # Build card vocabulary
    all_cards = set()
    for i in range(1, 8):
        col = f"card_{i}"
        if col in game_data.columns:
            all_cards.update(game_data[col].dropna().unique())
    card_to_idx = {card: idx + 1 for idx, card in enumerate(sorted(all_cards))}

    emb_model = embedding_model.create_model(card_to_idx)
    emb_model.fit(
        game_train, game_train["won"],
        game_val, game_val["won"],
    )
    emb_proba = embedding_model.predict_proba(emb_model, game_test)
    emb_metrics = evaluate_model(y_test[:len(emb_proba)], emb_proba)
    emb_metrics["model_name"] = embedding_model.MODEL_NAME
    emb_metrics["description"] = embedding_model.MODEL_DESCRIPTION
    emb_metrics["training_history"] = emb_model.training_history
    all_metrics["embedding"] = emb_metrics
    print(f"  AUC: {emb_metrics['auc']:.4f} | Accuracy: {emb_metrics['accuracy']:.4f} | MAE: {emb_metrics['mae']:.4f}")

    with open(MODELS_DIR / "embedding.pkl", "wb") as f:
        pickle.dump(emb_model, f)

    # Save card_to_idx for the Streamlit app
    with open(MODELS_DIR / "card_to_idx.json", "w") as f:
        json.dump(card_to_idx, f)

    # --- Save all metrics ---
    print("\n" + "=" * 60)
    print("RESULTS SUMMARY")
    print("=" * 60)

    # Print comparison table
    print(f"\n{'Model':<25} {'AUC':>8} {'Accuracy':>10} {'MAE':>8} {'RMSE':>8} {'LogLoss':>10}")
    print("-" * 75)
    for key in ["logistic_regression", "random_forest", "xgboost", "neural_net", "embedding"]:
        m = all_metrics[key]
        print(f"{m['model_name']:<25} {m['auc']:>8.4f} {m['accuracy']:>10.4f} {m['mae']:>8.4f} {m['rmse']:>8.4f} {m['log_loss']:>10.4f}")

    # Save metrics JSON
    metrics_path = MODELS_DIR / "metrics.json"
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2, default=str)
    print(f"\nMetrics saved to {metrics_path}")

    # Save feature columns for app
    with open(MODELS_DIR / "feature_columns.json", "w") as f:
        json.dump(FEATURE_COLUMNS, f)

    print("\nAll models trained and saved!")
    return all_metrics


if __name__ == "__main__":
    train_all()
