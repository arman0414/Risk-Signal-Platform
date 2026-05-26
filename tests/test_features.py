"""Tests for feature engineering module."""

from src.data.features import get_engineered_feature_names, get_feature_columns


def test_engineered_features_shape(synthetic_df):
    """Engineered features should preserve row count and add new columns."""
    assert len(synthetic_df) == 500
    for name in get_engineered_feature_names():
        assert name in synthetic_df.columns


def test_no_nans_in_engineered(synthetic_df):
    """Numeric engineered features should not contain NaN values."""
    numeric_cols = [
        "velocity_1h",
        "amount_zscore",
        "time_of_day_bucket",
        "unusual_hour_flag",
        "amount_pca_ratio",
    ]
    for col in numeric_cols:
        assert synthetic_df[col].isna().sum() == 0, f"NaNs found in {col}"


def test_velocity_positive(synthetic_df):
    """Velocity counts should be at least 1."""
    assert (synthetic_df["velocity_1h"] >= 1).all()


def test_unusual_hour_flag_binary(synthetic_df):
    """Unusual hour flag should be 0 or 1."""
    assert set(synthetic_df["unusual_hour_flag"].unique()).issubset({0, 1})


def test_device_fingerprint_format(synthetic_df):
    """Device fingerprint hash should be 12-char hex strings."""
    hashes = synthetic_df["device_fingerprint_hash"]
    assert hashes.str.len().eq(12).all()


def test_feature_columns_include_engineered():
    """Feature column list should include base PCA features and engineered signals."""
    cols = get_feature_columns()
    assert "Amount" in cols
    assert "velocity_1h" in cols
    assert "V1" in cols
    assert len(cols) == 34  # 28 V + Amount + 5 engineered numeric
