"""Neural Network (MLP) model using PyTorch."""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


MODEL_NAME = "Neural Network (MLP)"
MODEL_DESCRIPTION = (
    "A multi-layer perceptron with 3 hidden layers, ReLU activations, and dropout. "
    "Connects to deep learning fundamentals — learns non-linear feature representations "
    "through backpropagation. More flexible than tree models but requires careful tuning."
)


class HandMLP(nn.Module):
    """Multi-layer perceptron for hand evaluation."""

    def __init__(self, input_dim: int, hidden_dims: list[int] = None, dropout: float = 0.3):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [128, 64, 32]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.ReLU(),
                nn.BatchNorm1d(h_dim),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim

        layers.append(nn.Linear(prev_dim, 1))
        layers.append(nn.Sigmoid())

        self.network = nn.Sequential(*layers)

    def forward(self, x):
        return self.network(x).squeeze(-1)


class NeuralNetModel:
    """Wrapper that provides a scikit-learn-like interface for the PyTorch MLP."""

    def __init__(
        self,
        hidden_dims: list[int] = None,
        dropout: float = 0.3,
        lr: float = 0.001,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 10,
    ):
        self.hidden_dims = hidden_dims or [128, 64, 32]
        self.dropout = dropout
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience

        self.scaler = StandardScaler()
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.training_history = {"train_loss": [], "val_loss": []}

    def fit(self, X_train, y_train, X_val=None, y_val=None):
        """Train the neural network."""
        # Scale features
        X_scaled = self.scaler.fit_transform(X_train)

        # Create model
        self.model = HandMLP(X_scaled.shape[1], self.hidden_dims, self.dropout).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.BCELoss()

        # Create data loader
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        y_tensor = torch.FloatTensor(y_train.values if hasattr(y_train, 'values') else y_train).to(self.device)
        train_dataset = TensorDataset(X_tensor, y_tensor)
        train_loader = DataLoader(train_dataset, batch_size=self.batch_size, shuffle=True)

        # Validation data
        if X_val is not None and y_val is not None:
            X_val_scaled = self.scaler.transform(X_val)
            X_val_t = torch.FloatTensor(X_val_scaled).to(self.device)
            y_val_t = torch.FloatTensor(y_val.values if hasattr(y_val, 'values') else y_val).to(self.device)

        # Training loop with early stopping
        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for X_batch, y_batch in train_loader:
                optimizer.zero_grad()
                preds = self.model(X_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_train_loss = epoch_loss / n_batches
            self.training_history["train_loss"].append(avg_train_loss)

            # Validation
            if X_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_preds = self.model(X_val_t)
                    val_loss = criterion(val_preds, y_val_t).item()
                self.training_history["val_loss"].append(val_loss)

                if val_loss < best_val_loss:
                    best_val_loss = val_loss
                    patience_counter = 0
                    best_state = {k: v.cpu().clone() for k, v in self.model.state_dict().items()}
                else:
                    patience_counter += 1

                if patience_counter >= self.patience:
                    print(f"  Early stopping at epoch {epoch + 1}")
                    break

                if (epoch + 1) % 10 == 0:
                    print(f"  Epoch {epoch+1}/{self.epochs} - train_loss: {avg_train_loss:.4f}, val_loss: {val_loss:.4f}")
            else:
                self.training_history["val_loss"].append(avg_train_loss)

        # Restore best weights
        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        return self

    def predict_proba(self, X):
        """Predict win probabilities."""
        self.model.eval()
        X_scaled = self.scaler.transform(X)
        X_tensor = torch.FloatTensor(X_scaled).to(self.device)
        with torch.no_grad():
            probs = self.model(X_tensor).cpu().numpy()
        # Return shape (n_samples, 2) for sklearn compatibility
        return np.column_stack([1 - probs, probs])

    def predict(self, X):
        """Predict binary class."""
        proba = self.predict_proba(X)[:, 1]
        return (proba >= 0.5).astype(int)


def create_model() -> NeuralNetModel:
    """Create a neural network model."""
    return NeuralNetModel(
        hidden_dims=[128, 64, 32],
        dropout=0.3,
        lr=0.001,
        epochs=50,
        batch_size=256,
        patience=10,
    )


def get_feature_importance(model: NeuralNetModel, feature_names: list[str]) -> dict[str, float]:
    """
    Approximate feature importance via input gradient magnitude.
    """
    if model.model is None:
        return {name: 0.0 for name in feature_names}

    model.model.eval()
    # Use a dummy input and compute gradients
    dummy = torch.zeros(1, len(feature_names), requires_grad=True, device=model.device)
    output = model.model(dummy)
    output.backward()
    grads = dummy.grad.abs().detach().cpu().numpy()[0]
    return dict(zip(feature_names, grads))


def predict_proba(model: NeuralNetModel, X: np.ndarray) -> np.ndarray:
    """Predict win probability."""
    return model.predict_proba(X)[:, 1]
