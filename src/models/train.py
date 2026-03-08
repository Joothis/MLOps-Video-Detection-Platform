"""
Model Training Module
=====================
Trains a PyTorch neural network with full MLflow experiment tracking.
Logs hyperparameters, metrics, and the trained model artifact.
"""

import logging
from pathlib import Path
from typing import Optional

import mlflow
import mlflow.pytorch
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")


class RegressionNet(nn.Module):
    """Multi-layer regression network with dropout and batch normalization."""

    def __init__(self, input_dim: int, hidden_dims: list[int] = None, dropout: float = 0.2):
        super().__init__()
        if hidden_dims is None:
            hidden_dims = [64, 32, 16]

        layers = []
        prev_dim = input_dim
        for h_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, h_dim),
                nn.BatchNorm1d(h_dim),
                nn.ReLU(),
                nn.Dropout(dropout),
            ])
            prev_dim = h_dim
        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.network(x).squeeze(-1)


def create_data_loaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 64,
) -> tuple[DataLoader, DataLoader]:
    """Create PyTorch DataLoaders from numpy arrays."""
    train_ds = TensorDataset(
        torch.from_numpy(X_train).float(),
        torch.from_numpy(y_train).float(),
    )
    test_ds = TensorDataset(
        torch.from_numpy(X_test).float(),
        torch.from_numpy(y_test).float(),
    )
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False)
    return train_loader, test_loader


def train_model(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    hidden_dims: Optional[list[int]] = None,
    epochs: int = 50,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    dropout: float = 0.2,
    experiment_name: str = "mlops-regression",
) -> tuple[RegressionNet, dict]:
    """
    Train a regression model with MLflow tracking.
    Returns the trained model and a metrics dict.
    """
    if hidden_dims is None:
        hidden_dims = [64, 32, 16]

    mlflow.set_experiment(experiment_name)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    logger.info(f"Training on device: {device}")

    input_dim = X_train.shape[1]
    model = RegressionNet(input_dim, hidden_dims, dropout).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    criterion = nn.MSELoss()

    train_loader, test_loader = create_data_loaders(
        X_train, y_train, X_test, y_test, batch_size
    )

    with mlflow.start_run():
        # Log hyperparameters
        mlflow.log_params({
            "input_dim": input_dim,
            "hidden_dims": str(hidden_dims),
            "epochs": epochs,
            "learning_rate": learning_rate,
            "batch_size": batch_size,
            "dropout": dropout,
            "optimizer": "Adam",
        })

        best_val_loss = float("inf")
        best_model_state = None

        for epoch in range(epochs):
            # Training phase
            model.train()
            train_loss = 0.0
            for X_batch, y_batch in train_loader:
                X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                optimizer.zero_grad()
                preds = model(X_batch)
                loss = criterion(preds, y_batch)
                loss.backward()
                optimizer.step()
                train_loss += loss.item() * len(X_batch)

            train_loss /= len(train_loader.dataset)

            # Validation phase
            model.eval()
            val_loss = 0.0
            with torch.no_grad():
                for X_batch, y_batch in test_loader:
                    X_batch, y_batch = X_batch.to(device), y_batch.to(device)
                    preds = model(X_batch)
                    loss = criterion(preds, y_batch)
                    val_loss += loss.item() * len(X_batch)

            val_loss /= len(test_loader.dataset)

            # Log metrics per epoch
            mlflow.log_metrics({
                "train_loss": train_loss,
                "val_loss": val_loss,
            }, step=epoch)

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_model_state = model.state_dict().copy()

            if (epoch + 1) % 10 == 0:
                logger.info(
                    f"Epoch {epoch + 1}/{epochs} — "
                    f"Train Loss: {train_loss:.6f}, Val Loss: {val_loss:.6f}"
                )

        # Restore best model
        if best_model_state is not None:
            model.load_state_dict(best_model_state)

        # Final metrics
        final_metrics = {
            "best_val_loss": best_val_loss,
            "final_train_loss": train_loss,
        }
        mlflow.log_metrics(final_metrics)

        # Log model artifact
        mlflow.pytorch.log_model(model, "model")

        # Save model locally
        MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model_path = MODEL_DIR / "model.pt"
        torch.save(model.state_dict(), model_path)
        logger.info(f"Model saved to {model_path}")

        logger.info(f"Training complete — Best Val Loss: {best_val_loss:.6f}")

    return model, final_metrics


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data.ingest import generate_synthetic_data
    from src.features.feature_engineering import FeatureEngineer

    df = generate_synthetic_data(n_samples=2000, n_features=10)
    engineer = FeatureEngineer()
    splits = engineer.fit_transform(df)

    model, metrics = train_model(
        splits["X_train"], splits["y_train"],
        splits["X_test"], splits["y_test"],
        epochs=50,
    )
    print(f"Metrics: {metrics}")
