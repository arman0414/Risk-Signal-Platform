"""Stratified train/test splitting utilities."""

from typing import Any

import pandas as pd
from sklearn.model_selection import train_test_split


def stratified_split(
    df: pd.DataFrame,
    target_col: str = "Class",
    test_size: float = 0.2,
    random_state: int = 42,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split data into stratified train and test sets.

    Args:
        df: Input DataFrame with target column.
        target_col: Name of the binary classification target.
        test_size: Fraction of data for test set.
        random_state: Random seed for reproducibility.

    Returns:
        Tuple of (train_df, test_df).
    """
    train_df, test_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df[target_col],
    )
    return train_df.reset_index(drop=True), test_df.reset_index(drop=True)


def prepare_xy(
    df: pd.DataFrame,
    feature_cols: list[str],
    target_col: str = "Class",
) -> tuple[Any, Any]:
    """Extract feature matrix X and target vector y from DataFrame.

    Args:
        df: Input DataFrame.
        feature_cols: List of feature column names.
        target_col: Target column name.

    Returns:
        Tuple of (X, y) as numpy arrays.
    """
    X = df[feature_cols].values
    y = df[target_col].values
    return X, y
