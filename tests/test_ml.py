"""Tests for ML training and prediction."""

import pytest

from src.data.splits import stratified_split
from src.ml.evaluation import compute_metrics
from src.ml.predict import RiskPredictor
from src.ml.train import train_models


@pytest.fixture
def trained_artifacts(synthetic_df, tmp_path):
    """Train models in temp directory."""
    model_dir = tmp_path / "models"
    model_dir.mkdir()
    from src.config import get_settings

    settings = get_settings()
    original_paths = (
        settings.model_path,
        settings.logistic_model_path,
        settings.metrics_path,
        settings.feature_importance_path,
    )

    # Patch paths via direct assignment on cached settings
    object.__setattr__(settings, "model_path", model_dir / "risk_classifier.joblib")
    object.__setattr__(settings, "logistic_model_path", model_dir / "logistic_classifier.joblib")
    object.__setattr__(settings, "metrics_path", model_dir / "metrics.json")
    object.__setattr__(settings, "feature_importance_path", model_dir / "feature_importance.json")

    result = train_models(synthetic_df, model_dir=model_dir)
    yield result, settings
    for orig, attr in zip(
        original_paths,
        ["model_path", "logistic_model_path", "metrics_path", "feature_importance_path"],
        strict=True,
    ):
        object.__setattr__(settings, attr, orig)


def test_stratified_split(synthetic_df):
    """Train/test split should preserve both classes."""
    train, test = stratified_split(synthetic_df)
    assert len(train) + len(test) == len(synthetic_df)
    assert train["Class"].nunique() == 2
    assert test["Class"].nunique() == 2


def test_train_models_persist(trained_artifacts):
    """Training should save model files and metrics."""
    result, settings = trained_artifacts
    assert settings.model_path.exists()
    assert settings.logistic_model_path.exists()
    assert settings.metrics_path.exists()
    assert "random_forest" in result["metrics"]
    rf = result["metrics"]["random_forest"]
    assert "precision" in rf
    assert "roc_auc" in rf


def test_predictor_load_and_predict(trained_artifacts, synthetic_df):
    """Predictor should load model and return valid scores."""
    _, settings = trained_artifacts
    predictor = RiskPredictor(model_path=settings.model_path)
    row = synthetic_df.iloc[0]
    score = predictor.predict_proba(row)
    assert 0 <= score <= 1
    label = predictor.predict(row)
    assert label in (0, 1)


def test_predict_batch_shape(trained_artifacts, synthetic_df):
    """Batch prediction should return arrays matching input length."""
    _, settings = trained_artifacts
    predictor = RiskPredictor(model_path=settings.model_path)
    labels, proba = predictor.predict_batch(synthetic_df.head(10))
    assert len(labels) == 10
    assert len(proba) == 10


def test_compute_metrics():
    """Metrics computation should return expected keys."""
    import numpy as np

    y_true = np.array([0, 1, 1, 0, 1])
    y_pred = np.array([0, 1, 0, 0, 1])
    y_proba = np.array([0.1, 0.9, 0.4, 0.2, 0.8])
    metrics = compute_metrics(y_true, y_pred, y_proba)
    assert "f1" in metrics
    assert "roc_auc" in metrics
    assert len(metrics["confusion_matrix"]) == 2
