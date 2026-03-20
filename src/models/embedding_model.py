"""
Card Embedding Model (stretch goal).

Learns vector representations for each card, then averages them
to represent a hand. This is the "deep learning" approach that
treats cards as tokens similar to words in NLP.
"""

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


MODEL_NAME = "Card Embedding Model"
MODEL_DESCRIPTION = (
    "Learns a dense vector (embedding) for each card, similar to word embeddings "
    "in NLP. The hand representation is the average of its card embeddings, passed "
    "through a prediction head. Can capture card synergies that feature engineering misses."
)


class CardEmbeddingNet(nn.Module):
    """Neural network that learns card embeddings."""

    def __init__(self, num_cards: int, embedding_dim: int = 32, hidden_dim: int = 64):
        super().__init__()
        self.embedding = nn.Embedding(num_cards + 1, embedding_dim, padding_idx=0)
        self.predictor = nn.Sequential(
            nn.Linear(embedding_dim + 1, hidden_dim),  # +1 for on_play
            nn.ReLU(),
            nn.BatchNorm1d(hidden_dim),
            nn.Dropout(0.3),
            nn.Linear(hidden_dim, 32),
            nn.ReLU(),
            nn.Dropout(0.2),
            nn.Linear(32, 1),
            nn.Sigmoid(),
        )

    def forward(self, card_ids, on_play):
        """
        Args:
            card_ids: (batch, 7) tensor of card indices
            on_play: (batch, 1) tensor
        """
        embeds = self.embedding(card_ids)  # (batch, 7, embed_dim)
        hand_repr = embeds.mean(dim=1)     # (batch, embed_dim)
        combined = torch.cat([hand_repr, on_play], dim=1)
        return self.predictor(combined).squeeze(-1)


class EmbeddingModel:
    """Wrapper with scikit-learn-like interface for the embedding model."""

    def __init__(
        self,
        card_to_idx: dict[str, int] = None,
        embedding_dim: int = 32,
        lr: float = 0.001,
        epochs: int = 50,
        batch_size: int = 256,
        patience: int = 10,
    ):
        self.card_to_idx = card_to_idx or {}
        self.embedding_dim = embedding_dim
        self.lr = lr
        self.epochs = epochs
        self.batch_size = batch_size
        self.patience = patience
        self.model = None
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.training_history = {"train_loss": [], "val_loss": []}

    def _encode_hands(self, game_df):
        """Convert card names to integer indices."""
        card_ids = np.zeros((len(game_df), 7), dtype=np.int64)
        for i in range(7):
            col = f"card_{i+1}"
            if col in game_df.columns:
                card_ids[:, i] = game_df[col].map(
                    lambda x: self.card_to_idx.get(str(x), 0)
                ).values
        on_play = game_df["on_play"].values.astype(np.float32) if "on_play" in game_df.columns else np.zeros(len(game_df), dtype=np.float32)
        return card_ids, on_play

    def fit(self, game_df_train, y_train, game_df_val=None, y_val=None):
        """Train the embedding model on raw game data (not feature-engineered)."""
        num_cards = len(self.card_to_idx)
        self.model = CardEmbeddingNet(num_cards, self.embedding_dim).to(self.device)
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.lr, weight_decay=1e-4)
        criterion = nn.BCELoss()

        # Encode training data
        card_ids, on_play = self._encode_hands(game_df_train)
        card_ids_t = torch.LongTensor(card_ids).to(self.device)
        on_play_t = torch.FloatTensor(on_play).unsqueeze(1).to(self.device)
        y_t = torch.FloatTensor(y_train.values if hasattr(y_train, 'values') else y_train).to(self.device)

        train_ds = TensorDataset(card_ids_t, on_play_t, y_t)
        train_loader = DataLoader(train_ds, batch_size=self.batch_size, shuffle=True)

        # Encode validation data
        if game_df_val is not None and y_val is not None:
            val_ids, val_play = self._encode_hands(game_df_val)
            val_ids_t = torch.LongTensor(val_ids).to(self.device)
            val_play_t = torch.FloatTensor(val_play).unsqueeze(1).to(self.device)
            y_val_t = torch.FloatTensor(y_val.values if hasattr(y_val, 'values') else y_val).to(self.device)

        best_val_loss = float("inf")
        patience_counter = 0
        best_state = None

        for epoch in range(self.epochs):
            self.model.train()
            epoch_loss = 0.0
            n_batches = 0

            for ids_batch, play_batch, y_batch in train_loader:
                optimizer.zero_grad()
                preds = self.model(ids_batch, play_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()
                epoch_loss += loss.item()
                n_batches += 1

            avg_loss = epoch_loss / n_batches
            self.training_history["train_loss"].append(avg_loss)

            if game_df_val is not None:
                self.model.eval()
                with torch.no_grad():
                    val_preds = self.model(val_ids_t, val_play_t)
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
                    print(f"  Epoch {epoch+1}/{self.epochs} - loss: {avg_loss:.4f}, val_loss: {val_loss:.4f}")

        if best_state is not None:
            self.model.load_state_dict({k: v.to(self.device) for k, v in best_state.items()})

        return self

    def predict_proba_from_game_data(self, game_df):
        """Predict from raw game data."""
        self.model.eval()
        card_ids, on_play = self._encode_hands(game_df)
        card_ids_t = torch.LongTensor(card_ids).to(self.device)
        on_play_t = torch.FloatTensor(on_play).unsqueeze(1).to(self.device)
        with torch.no_grad():
            probs = self.model(card_ids_t, on_play_t).cpu().numpy()
        return np.column_stack([1 - probs, probs])

    def predict_proba(self, X):
        """Compatibility method — not usable without raw card data."""
        raise NotImplementedError(
            "EmbeddingModel needs raw card names, not feature vectors. "
            "Use predict_proba_from_game_data() instead."
        )

    def get_card_embeddings(self) -> dict[str, np.ndarray]:
        """Return learned embeddings for each card."""
        if self.model is None:
            return {}
        idx_to_card = {v: k for k, v in self.card_to_idx.items()}
        weights = self.model.embedding.weight.detach().cpu().numpy()
        return {idx_to_card[i]: weights[i] for i in idx_to_card if i < len(weights)}


def create_model(card_to_idx: dict[str, int] = None) -> EmbeddingModel:
    """Create an embedding model."""
    return EmbeddingModel(card_to_idx=card_to_idx or {})


def predict_proba(model: EmbeddingModel, game_df) -> np.ndarray:
    """Predict win probability from game data."""
    return model.predict_proba_from_game_data(game_df)[:, 1]
