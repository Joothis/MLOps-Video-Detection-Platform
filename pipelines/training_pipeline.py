"""
Training Pipeline
=================
End-to-end orchestration: ingest → validate → engineer → train → evaluate → register.
Can be triggered manually or via CI/CD.
"""

import logging
import sys
from pathlib import Path

import mlflow

from src.data.ingest import ingest_data
from src.data.validate import validate_dataset
from src.features.feature_engineering import FeatureEngineer
from src.models.train import train_model
from src.models.evaluate import evaluate_model, check_model_quality

logger = logging.getLogger(__name__)


def run_training_pipeline(
    n_samples: int = 2000,
    n_features: int = 10,
    epochs: int = 50,
    learning_rate: float = 1e-3,
    batch_size: int = 64,
    min_r2_threshold: float = 0.5,
) -> dict:
    """
    Execute the full training pipeline.

    Steps:
    1. Data ingestion (synthetic for demo)
    2. Data validation
    3. Feature engineering + train/test split
    4. Model training with MLflow tracking
    5. Model evaluation
    6. Quality gate check

    Returns pipeline results dict.
    """
    results = {"status": "started"}

    # ── Step 1: Data Ingestion ──────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 1: Data Ingestion")
    logger.info("=" * 60)
    df = ingest_data(synthetic=True, n_samples=n_samples, n_features=n_features)
    results["data_shape"] = df.shape
    logger.info(f"Data shape: {df.shape}")

    # ── Step 2: Data Validation ─────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 2: Data Validation")
    logger.info("=" * 60)
    validation = validate_dataset(df, target_column="target")
    if not validation.is_valid:
        results["status"] = "failed"
        results["reason"] = "Data validation failed"
        logger.error("Pipeline aborted: data validation failed")
        logger.error(validation.summary())
        return results
    results["validation"] = "passed"

    # ── Step 3: Feature Engineering ─────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 3: Feature Engineering")
    logger.info("=" * 60)
    engineer = FeatureEngineer(target_column="target")
    splits = engineer.fit_transform(df)
    engineer.save_processed_data(splits)
    results["train_samples"] = splits["X_train"].shape[0]
    results["test_samples"] = splits["X_test"].shape[0]

    # ── Step 4: Model Training ──────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 4: Model Training")
    logger.info("=" * 60)
    model, train_metrics = train_model(
        splits["X_train"],
        splits["y_train"],
        splits["X_test"],
        splits["y_test"],
        epochs=epochs,
        learning_rate=learning_rate,
        batch_size=batch_size,
    )
    results["training_metrics"] = train_metrics

    # ── Step 5: Model Evaluation ────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 5: Model Evaluation")
    logger.info("=" * 60)
    eval_metrics = evaluate_model(model, splits["X_test"], splits["y_test"])
    results["evaluation_metrics"] = eval_metrics

    # ── Step 6: Quality Gate ────────────────────────────────────────────
    logger.info("=" * 60)
    logger.info("STEP 6: Quality Gate")
    logger.info("=" * 60)
    passed = check_model_quality(eval_metrics, min_r2=min_r2_threshold)
    results["quality_gate"] = "passed" if passed else "failed"
    results["status"] = "completed" if passed else "quality_gate_failed"

    logger.info("=" * 60)
    logger.info(f"Pipeline finished — Status: {results['status']}")
    logger.info("=" * 60)

    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    results = run_training_pipeline()
    print(f"\nPipeline Results: {results}")
    if results["status"] != "completed":
        sys.exit(1)
