"""Engineered risk signal features for fraud detection."""

import hashlib

import pandas as pd


def _time_bucket_hours(time_seconds: pd.Series, bucket_size: int = 3600) -> pd.Series:
    """Convert Time (seconds) into hour-based buckets for pseudo-segmentation."""
    return (time_seconds // bucket_size).astype(int)


def engineer_risk_signals(df: pd.DataFrame) -> pd.DataFrame:
    """Engineer risk signal features from raw transaction data.

    Adds the following signals:
    - velocity_1h: Rolling count of transactions in the same 1-hour time bucket.
    - amount_zscore: Z-score of Amount relative to pseudo-segment (time bucket) mean.
    - time_of_day_bucket: Hour-of-day bucket (0-23) derived from Time column.
    - unusual_hour_flag: Binary flag for transactions outside typical hours (6am-10pm).
    - amount_pca_ratio: Ratio of Amount to mean absolute value of V1-V5.
    - device_fingerprint_hash: Hash bucket of (V14, V17, V12) as pseudo-device ID.

    Args:
        df: Raw DataFrame with Time, V1-V28, Amount, Class columns.

    Returns:
        DataFrame with original columns plus engineered features.
    """
    result = df.copy()

    # Velocity signal: transaction count within same 1-hour bucket
    time_bucket = _time_bucket_hours(result["Time"])
    result["time_bucket"] = time_bucket
    result["velocity_1h"] = result.groupby("time_bucket")["Time"].transform("count")

    # Amount anomaly: z-score within pseudo-segment (time bucket)
    segment_mean = result.groupby("time_bucket")["Amount"].transform("mean")
    segment_std = result.groupby("time_bucket")["Amount"].transform("std").replace(0, 1)
    result["amount_zscore"] = (result["Amount"] - segment_mean) / segment_std

    # Time-of-day features
    result["time_of_day_bucket"] = ((result["Time"] % 86400) // 3600).astype(int)
    result["unusual_hour_flag"] = (
        (result["time_of_day_bucket"] < 6) | (result["time_of_day_bucket"] > 22)
    ).astype(int)

    # Amount / PCA-feature interaction ratio
    pca_mean_abs = result[["V1", "V2", "V3", "V4", "V5"]].abs().mean(axis=1)
    result["amount_pca_ratio"] = result["Amount"] / pca_mean_abs.replace(0, 1e-6)

    # Device fingerprint proxy from top discriminators (V14, V17, V12)
    def _fingerprint_hash(row: pd.Series) -> str:
        key = f"{row['V14']:.4f}|{row['V17']:.4f}|{row['V12']:.4f}"
        return hashlib.md5(key.encode()).hexdigest()[:12]

    result["device_fingerprint_hash"] = result.apply(_fingerprint_hash, axis=1)

    return result


def get_feature_columns() -> list[str]:
    """Return list of columns used as ML model features."""
    base = [f"V{i}" for i in range(1, 29)] + ["Amount"]
    engineered = [
        "velocity_1h",
        "amount_zscore",
        "time_of_day_bucket",
        "unusual_hour_flag",
        "amount_pca_ratio",
    ]
    return base + engineered


def get_engineered_feature_names() -> list[str]:
    """Return names of engineered risk signal columns only."""
    return [
        "velocity_1h",
        "amount_zscore",
        "time_of_day_bucket",
        "unusual_hour_flag",
        "amount_pca_ratio",
        "device_fingerprint_hash",
    ]
