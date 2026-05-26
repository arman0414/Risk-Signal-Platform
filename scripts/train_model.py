#!/usr/bin/env python3
"""CLI entry point for model training."""

import sys
from pathlib import Path

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from loguru import logger

from src.config import get_settings
from src.data.features import engineer_risk_signals
from src.data.loader import load_creditcard_data
from src.ml.train import train_models


def main() -> None:
    """Load data, engineer features, train models, and print metrics."""
    settings = get_settings()
    logger.info("Starting model training pipeline")

    df = load_creditcard_data(settings.data_raw_path)
    df = engineer_risk_signals(df)

    processed_path = settings.data_processed_path
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(processed_path, index=False)
    logger.info("Saved processed features to {}", processed_path)

    result = train_models(df)
    rf_metrics = result["metrics"]["random_forest"]
    logger.info("Random Forest metrics: {}", rf_metrics)
    logger.info("Training complete.")


if __name__ == "__main__":
    main()
