"""
Retraining Pipeline
===================
Monitors data drift and triggers retraining when distribution shift is detected.
Designed to run on a schedule (e.g., via Prefect, Airflow, or cron).
"""

import logging
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.data.ingest import generate_synthetic_data
from src.data.validate import validate_dataset

logger = logging.getLogger(__name__)


def simulate_data_drift(
    reference_data: pd.DataFrame,
    drift_magnitude: float = 2.0,
    random_seed: int = 99,
) -> pd.DataFrame:
    """
    Simulate incoming data with distribution shift for demo purposes.
    Adds a bias to feature columns to mimic real-world drift.
    """
    rng = np.random.default_rng(random_seed)
    drifted = reference_data.copy()
    feature_cols = [c for c in drifted.columns if c != "target"]

    for col in feature_cols:
        drift = rng.uniform(-drift_magnitude, drift_magnitude)
        drifted[col] = drifted[col] + drift

    logger.info(f"Simulated drift with magnitude {drift_magnitude}")
    return drifted


def detect_drift(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    threshold: float = 0.05,
) -> dict:
    """
    Detect data drift using Evidently AI.
    Falls back to a simple statistical test if Evidently is unavailable.
    """
    try:
        from evidently.report import Report
        from evidently.metric_preset import DataDriftPreset

        report = Report(metrics=[DataDriftPreset()])
        report.run(reference_data=reference_data, current_data=current_data)

        # Save report
        report_path = Path("monitoring/drift_report.html")
        report_path.parent.mkdir(parents=True, exist_ok=True)
        report.save_html(str(report_path))
        logger.info(f"Drift report saved to {report_path}")

        result = report.as_dict()
        drift_detected = result["metrics"][0]["result"]["dataset_drift"]

        return {
            "drift_detected": drift_detected,
            "method": "evidently",
            "report_path": str(report_path),
        }

    except ImportError:
        logger.warning("Evidently not available, using fallback drift detection")
        return _fallback_drift_detection(reference_data, current_data, threshold)


def _fallback_drift_detection(
    reference_data: pd.DataFrame,
    current_data: pd.DataFrame,
    threshold: float = 0.05,
) -> dict:
    """Simple mean-shift drift detection as fallback."""
    feature_cols = [c for c in reference_data.columns if c != "target"]
    drifted_features = []

    for col in feature_cols:
        ref_mean = reference_data[col].mean()
        ref_std = reference_data[col].std()
        cur_mean = current_data[col].mean()

        if ref_std > 0:
            z_shift = abs(cur_mean - ref_mean) / ref_std
            if z_shift > 2.0:  # More than 2 standard deviations
                drifted_features.append(col)

    drift_detected = len(drifted_features) > len(feature_cols) * threshold
    return {
        "drift_detected": drift_detected,
        "drifted_features": drifted_features,
        "drifted_count": len(drifted_features),
        "method": "statistical_fallback",
    }


def run_retraining_pipeline(
    drift_magnitude: float = 2.0,
) -> dict:
    """
    Full retraining pipeline:
    1. Generate reference data
    2. Simulate new (drifted) data
    3. Detect drift
    4. If drift detected → retrain model
    5. Validate new model
    """
    results = {"status": "started"}

    # Step 1: Load reference data
    logger.info("Loading reference dataset...")
    reference_data = generate_synthetic_data(n_samples=1000, n_features=10, random_seed=42)

    # Step 2: Simulate incoming data with drift
    logger.info("Simulating incoming data with potential drift...")
    current_data = simulate_data_drift(reference_data, drift_magnitude=drift_magnitude)

    # Step 3: Detect drift
    logger.info("Running drift detection...")
    drift_result = detect_drift(reference_data, current_data)
    results["drift"] = drift_result
    logger.info(f"Drift detected: {drift_result['drift_detected']}")

    if not drift_result["drift_detected"]:
        results["status"] = "no_drift_detected"
        logger.info("No significant drift detected. Skipping retraining.")
        return results

    # Step 4: Retrain if drift detected
    logger.info("Drift detected! Triggering retraining...")
    from pipelines.training_pipeline import run_training_pipeline

    training_results = run_training_pipeline(n_samples=2000, epochs=50)
    results["retraining"] = training_results
    results["status"] = "retrained" if training_results["status"] == "completed" else "retraining_failed"

    logger.info(f"Retraining pipeline finished — Status: {results['status']}")
    return results


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(name)s: %(message)s",
    )
    results = run_retraining_pipeline(drift_magnitude=2.0)
    print(f"\nRetraining Results: {results}")
    if results["status"] not in ("retrained", "no_drift_detected"):
        sys.exit(1)
