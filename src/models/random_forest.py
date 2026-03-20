"""Random Forest model."""

from sklearn.ensemble import RandomForestClassifier
import numpy as np


MODEL_NAME = "Random Forest"
MODEL_DESCRIPTION = (
    "An ensemble of decision trees that votes on the outcome. Handles non-linear "
    "relationships and feature interactions naturally. Provides built-in feature "
    "importance via impurity reduction."
)


def create_model() -> RandomForestClassifier:
    """Create a random forest classifier."""
    return RandomForestClassifier(
        n_estimators=200,
        max_depth=12,
        min_samples_leaf=20,
        max_features="sqrt",
        n_jobs=-1,
        random_state=42,
    )


def get_feature_importance(model: RandomForestClassifier, feature_names: list[str]) -> dict[str, float]:
    """Extract feature importance from the trained model."""
    importances = model.feature_importances_
    return dict(zip(feature_names, importances))


def predict_proba(model: RandomForestClassifier, X: np.ndarray) -> np.ndarray:
    """Predict win probability."""
    return model.predict_proba(X)[:, 1]
