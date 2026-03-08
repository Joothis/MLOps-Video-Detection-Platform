"""
Model Evaluation Module
=======================
Evaluates a trained model on test data with comprehensive metrics.
Generates classification/regression reports and logs everything to MLflow.
"""

import logging
from typing import Optional

import mlflow
import numpy as np
import torch
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

from src.models.train import RegressionNet

logger = logging.getLogger(__name__)


def evaluate_model(
    model: RegressionNet,
    X_test: np.ndarray,
    y_test: np.ndarray,
    log_to_mlflow: bool = True,
) -> dict:
    """
    Evaluate a trained regression model.
    Returns a dict of metrics: mse, rmse, mae, r2.
    """
    device = next(model.parameters()).device
    model.eval()

    with torch.no_grad():
        X_tensor = torch.from_numpy(X_test).float().to(device)
        predictions = model(X_tensor).cpu().numpy()

    mse = float(mean_squared_error(y_test, predictions))
    rmse = float(np.sqrt(mse))
    mae = float(mean_absolute_error(y_test, predictions))
    r2 = float(r2_score(y_test, predictions))

    metrics = {
        "test_mse": mse,
        "test_rmse": rmse,
        "test_mae": mae,
        "test_r2": r2,
    }

    logger.info(f"Evaluation Results:")
    for key, val in metrics.items():
        logger.info(f"  {key}: {val:.6f}")

    if log_to_mlflow:
        try:
            mlflow.log_metrics(metrics)
        except Exception:
            logger.warning("Could not log metrics to MLflow (no active run)")

    return metrics


def check_model_quality(
    metrics: dict,
    min_r2: float = 0.5,
    max_rmse: Optional[float] = None,
) -> bool:
    """
    Gate check: decide whether a model meets quality thresholds.
    Used in CI/CD to block deployment of underperforming models.
    """
    passed = True

    if metrics.get("test_r2", 0) < min_r2:
        logger.warning(f"R² ({metrics['test_r2']:.4f}) below threshold ({min_r2})")
        passed = False

    if max_rmse is not None and metrics.get("test_rmse", float("inf")) > max_rmse:
        logger.warning(f"RMSE ({metrics['test_rmse']:.4f}) above threshold ({max_rmse})")
        passed = False

    if passed:
        logger.info("Model PASSED quality gate")
    else:
        logger.warning("Model FAILED quality gate")

    return passed


def compare_models(current_metrics: dict, baseline_metrics: dict) -> dict:
    """
    Compare current model against a baseline.
    Returns improvement ratios for each metric.
    """
    comparison = {}
    for key in current_metrics:
        if key in baseline_metrics and baseline_metrics[key] != 0:
            improvement = (baseline_metrics[key] - current_metrics[key]) / abs(baseline_metrics[key])
            comparison[f"{key}_improvement"] = improvement

    # For R², higher is better (flip sign)
    if "test_r2_improvement" in comparison:
        comparison["test_r2_improvement"] = -comparison["test_r2_improvement"]

    logger.info("Model comparison:")
    for key, val in comparison.items():
        direction = "better" if val > 0 else "worse"
        logger.info(f"  {key}: {val:+.2%} ({direction})")

    return comparison


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from src.data.ingest import generate_synthetic_data
    from src.features.feature_engineering import FeatureEngineer
    from src.models.train import train_model

    df = generate_synthetic_data(n_samples=1000, n_features=10)
    engineer = FeatureEngineer()
    splits = engineer.fit_transform(df)

    model, _ = train_model(
        splits["X_train"], splits["y_train"],
        splits["X_test"], splits["y_test"],
        epochs=30,
    )

    metrics = evaluate_model(model, splits["X_test"], splits["y_test"])
    passed = check_model_quality(metrics, min_r2=0.5)
    print(f"Quality gate passed: {passed}")
