"""
Inference / Prediction Module
=============================
Loads a trained model and runs predictions on new data.
Designed to be used by the FastAPI service layer.
"""

import logging
from pathlib import Path
from typing import Optional

import numpy as np
import torch

from src.models.train import RegressionNet

logger = logging.getLogger(__name__)

MODEL_DIR = Path("models")


class ModelServer:
    """Manages model loading and inference."""

    def __init__(
        self,
        model_path: Optional[str] = None,
        input_dim: int = 10,
        hidden_dims: Optional[list[int]] = None,
    ):
        if hidden_dims is None:
            hidden_dims = [64, 32, 16]

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = RegressionNet(input_dim, hidden_dims).to(self.device)
        self.model_loaded = False

        if model_path:
            self.load_model(model_path)

    def load_model(self, model_path: str) -> None:
        """Load model weights from disk."""
        path = Path(model_path)
        if not path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")

        state_dict = torch.load(path, map_location=self.device, weights_only=True)
        self.model.load_state_dict(state_dict)
        self.model.eval()
        self.model_loaded = True
        logger.info(f"Model loaded from {model_path}")

    def predict(self, data: np.ndarray) -> np.ndarray:
        """Run inference on input data. Returns predictions as numpy array."""
        if not self.model_loaded:
            raise RuntimeError("Model not loaded. Call load_model() first.")

        self.model.eval()
        with torch.no_grad():
            tensor = torch.from_numpy(data).float().to(self.device)
            predictions = self.model(tensor).cpu().numpy()

        return predictions

    def predict_single(self, features: list[float]) -> float:
        """Run inference on a single sample."""
        data = np.array([features], dtype=np.float32)
        return float(self.predict(data)[0])

    def health_check(self) -> dict:
        """Return model server status."""
        return {
            "model_loaded": self.model_loaded,
            "device": str(self.device),
            "parameters": sum(p.numel() for p in self.model.parameters()),
        }


# Global singleton for the API layer
_model_server: Optional[ModelServer] = None


def get_model_server(
    model_path: Optional[str] = None,
    input_dim: int = 10,
) -> ModelServer:
    """Get or create the global ModelServer instance."""
    global _model_server
    if _model_server is None:
        default_path = model_path or str(MODEL_DIR / "model.pt")
        _model_server = ModelServer(input_dim=input_dim)
        try:
            _model_server.load_model(default_path)
        except FileNotFoundError:
            logger.warning(f"Model file not found at {default_path}. Server started without model.")
    return _model_server


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    server = get_model_server()
    status = server.health_check()
    print(f"Server status: {status}")

    if server.model_loaded:
        sample = np.random.randn(1, 10).astype(np.float32)
        pred = server.predict(sample)
        print(f"Prediction: {pred}")
