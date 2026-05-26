"""Tests for statistical analysis module."""

import numpy as np
import pandas as pd

from src.stats.analysis import (
    chi_square_categorical,
    compare_distributions,
    summary_statistics,
    t_test_amount,
)


def test_compare_distributions_keys(synthetic_df):
    """KS test should return expected keys."""
    legit = synthetic_df[synthetic_df["Class"] == 0]["Amount"]
    fraud = synthetic_df[synthetic_df["Class"] == 1]["Amount"]
    result = compare_distributions(legit, fraud)
    assert "statistic" in result
    assert "p_value" in result
    assert "interpretation" in result
    assert 0 <= result["p_value"] <= 1


def test_t_test_amount(synthetic_df):
    """Welch t-test should return group means and p-value."""
    result = t_test_amount(synthetic_df)
    assert "statistic" in result
    assert "p_value" in result
    assert "legit_mean" in result
    assert "fraud_mean" in result
    assert 0 <= result["p_value"] <= 1


def test_summary_statistics_structure(synthetic_df):
    """Summary stats should have per-class nested structure."""
    result = summary_statistics(synthetic_df, numeric_cols=["Amount"])
    assert "legitimate" in result
    assert "fraud" in result
    assert "mean" in result["legitimate"]["Amount"]
    assert "q75" in result["legitimate"]["Amount"]


def test_chi_square_categorical(synthetic_df):
    """Chi-square test should return dof and p-value."""
    result = chi_square_categorical(synthetic_df, "time_of_day_bucket", "Class")
    assert result["test"] == "chi_square"
    assert "degrees_of_freedom" in result
    assert 0 <= result["p_value"] <= 1


def test_different_distributions_low_pvalue():
    """Clearly different distributions should yield low p-value."""
    rng = np.random.default_rng(0)
    legit = pd.Series(rng.normal(0, 1, 200))
    fraud = pd.Series(rng.normal(5, 1, 200))
    result = compare_distributions(legit, fraud)
    assert result["p_value"] < 0.05
