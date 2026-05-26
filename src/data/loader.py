"""Load Kaggle Credit Card Fraud Detection dataset."""

from pathlib import Path

import pandas as pd
from loguru import logger


def load_creditcard_data(path: str | Path) -> pd.DataFrame:
    """Load the Kaggle creditcard.csv dataset.

    The dataset contains 284,807 transactions with 31 columns:
    Time, V1-V28 (PCA-transformed features), Amount, and Class (fraud label).

    Args:
        path: Path to creditcard.csv file.

    Returns:
        DataFrame with all original columns.

    Raises:
        FileNotFoundError: If the CSV file does not exist.
    """
    path = Path(path)
    if not path.exists():
        raise FileNotFoundError(
            f"Dataset not found at {path}. "
            "Download from Kaggle and place at data/raw/creditcard.csv"
        )

    logger.info("Loading credit card data from {}", path)
    df = pd.read_csv(path)
    logger.info("Loaded {} rows, {} columns", len(df), len(df.columns))
    return df
