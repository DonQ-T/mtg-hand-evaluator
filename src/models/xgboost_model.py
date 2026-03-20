"""XGBoost (Gradient Boosting) model."""

import xgboost as xgb
import numpy as np


MODEL_NAME = "XGBoost"
MODEL_DESCRIPTION = (
    "Gradient boosted decision trees — the state of the art for tabular data. "
    "Builds trees sequentially, where each tree corrects the errors of the previous "
    "ones. Typically the strongest model for structured/tabular prediction tasks."
)


def create_model() -> xgb.XGBClassifier:
    """Create an XGBoost classifier."""
    return xgb.XGBClassifier(
        n_estimators=300,
        max_depth=6,
        learning_rate=0.1,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=10,
        eval_metric="logloss",
        random_state=42,
        n_jobs=-1,
    )


def get_feature_importance(model: xgb.XGBClassifier, feature_names: list[str]) -> dict[str, float]:
    """Extract feature importance from the trained model."""
    importances = model.feature_importances_
    return dict(zip(feature_names, importances))


def predict_proba(model: xgb.XGBClassifier, X: np.ndarray) -> np.ndarray:
    """Predict win probability."""
    return model.predict_proba(X)[:, 1]
