"""Logistic Regression baseline model."""

from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
import numpy as np


MODEL_NAME = "Logistic Regression"
MODEL_DESCRIPTION = (
    "A linear model that predicts win probability as a weighted sum of features "
    "passed through a sigmoid function. Simple, fast, and interpretable — serves "
    "as the baseline to beat."
)


def create_model() -> Pipeline:
    """Create a logistic regression pipeline with standard scaling."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            max_iter=1000,
            C=1.0,
            solver="lbfgs",
            random_state=42,
        )),
    ])


def get_feature_importance(model: Pipeline, feature_names: list[str]) -> dict[str, float]:
    """Extract feature importance (coefficients) from the trained model."""
    clf = model.named_steps["clf"]
    coefs = clf.coef_[0]
    return dict(zip(feature_names, coefs))


def predict_proba(model: Pipeline, X: np.ndarray) -> np.ndarray:
    """Predict win probability for input features."""
    return model.predict_proba(X)[:, 1]
