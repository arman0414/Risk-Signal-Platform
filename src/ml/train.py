"""Train and persist fraud classification models."""

import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from loguru import logger
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression

from src.config import get_settings
from src.data.features import get_feature_columns
from src.data.splits import prepare_xy, stratified_split
from src.ml.evaluation import compute_metrics


def train_models(
    df: pd.DataFrame,
    model_dir: Path | None = None,
) -> dict[str, Any]:
    """Train Logistic Regression and Random Forest classifiers.

    Performs stratified 80/20 split, handles class imbalance with
    balanced class weights, persists both models and metrics.

    Args:
        df: DataFrame with features and Class target column.
        model_dir: Directory to save model artifacts.

    Returns:
        Dict containing metrics for both models and paths to saved artifacts.
    """
    settings = get_settings()
    model_dir = model_dir or settings.model_path.parent
    model_dir.mkdir(parents=True, exist_ok=True)

    feature_cols = get_feature_columns()
    train_df, test_df = stratified_split(df, random_state=settings.random_state)
    X_train, y_train = prepare_xy(train_df, feature_cols)
    X_test, y_test = prepare_xy(test_df, feature_cols)

    logger.info("Training Logistic Regression baseline...")
    lr_model = LogisticRegression(
        class_weight="balanced",
        max_iter=1000,
        random_state=settings.random_state,
    )
    lr_model.fit(X_train, y_train)
    lr_proba = lr_model.predict_proba(X_test)[:, 1]
    lr_pred = lr_model.predict(X_test)
    lr_metrics = compute_metrics(y_test, lr_pred, lr_proba)

    logger.info("Training Random Forest primary model...")
    rf_model = RandomForestClassifier(
        n_estimators=100,
        class_weight="balanced",
        random_state=settings.random_state,
        n_jobs=-1,
    )
    rf_model.fit(X_train, y_train)
    rf_proba = rf_model.predict_proba(X_test)[:, 1]
    rf_pred = rf_model.predict(X_test)
    rf_metrics = compute_metrics(y_test, rf_pred, rf_proba)

    lr_path = settings.logistic_model_path
    rf_path = settings.model_path
    joblib.dump(lr_model, lr_path)
    joblib.dump(rf_model, rf_path)
    logger.info("Saved models to {} and {}", lr_path, rf_path)

    feature_importance = dict(
        zip(feature_cols, rf_model.feature_importances_.tolist(), strict=True)
    )
    importance_path = settings.feature_importance_path
    with open(importance_path, "w") as f:
        json.dump(feature_importance, f, indent=2)

    all_metrics = {
        "logistic_regression": lr_metrics,
        "random_forest": rf_metrics,
        "train_size": len(train_df),
        "test_size": len(test_df),
    }
    metrics_path = settings.metrics_path
    with open(metrics_path, "w") as f:
        json.dump(all_metrics, f, indent=2)
    logger.info("Saved metrics to {}", metrics_path)

    return {
        "metrics": all_metrics,
        "feature_importance": feature_importance,
        "model_paths": {"logistic": str(lr_path), "random_forest": str(rf_path)},
    }
