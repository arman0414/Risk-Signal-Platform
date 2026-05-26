"""Model loading and prediction."""

from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from loguru import logger

from src.config import get_settings
from src.data.features import get_feature_columns


class RiskPredictor:
    """Load trained classifier and produce risk scores."""

    def __init__(self, model_path: Path | None = None) -> None:
        """Initialize predictor with model from disk.

        Args:
            model_path: Path to joblib model file; defaults to settings.
        """
        settings = get_settings()
        self.model_path = model_path or settings.model_path
        self.model = joblib.load(self.model_path)
        self.feature_cols = get_feature_columns()
        logger.info("Loaded model from {}", self.model_path)

    def predict_proba(self, features: pd.DataFrame | dict[str, Any]) -> float:
        """Return fraud probability for a single transaction.

        Args:
            features: DataFrame row or dict with feature values.

        Returns:
            Probability of fraud (0-1).
        """
        if isinstance(features, dict):
            features = pd.DataFrame([features])
        elif isinstance(features, pd.Series):
            features = features.to_frame().T
        X = features[self.feature_cols].values
        proba = self.model.predict_proba(X)[0]
        return float(proba[1])

    def predict(self, features: pd.DataFrame | dict[str, Any], threshold: float = 0.5) -> int:
        """Return binary fraud label.

        Args:
            features: Feature values for one transaction.
            threshold: Decision threshold for positive class.

        Returns:
            0 (legitimate) or 1 (fraud).
        """
        score = self.predict_proba(features)
        return 1 if score >= threshold else 0

    def predict_batch(self, df: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
        """Predict labels and probabilities for a batch.

        Args:
            df: DataFrame with feature columns.

        Returns:
            Tuple of (labels, probabilities).
        """
        X = df[self.feature_cols].values
        proba = self.model.predict_proba(X)[:, 1]
        labels = (proba >= get_settings().fraud_threshold).astype(int)
        return labels, proba
