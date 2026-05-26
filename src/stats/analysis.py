"""SciPy-based statistical hypothesis testing and distribution analysis."""

from typing import Any

import pandas as pd
from scipy import stats


def _interpret_pvalue(p_value: float, alpha: float = 0.05) -> str:
    """Generate plain-English interpretation of a p-value."""
    if p_value < alpha:
        return (
            f"The p-value ({p_value:.4e}) is below {alpha}, suggesting a statistically "
            "significant difference between groups."
        )
    return (
        f"The p-value ({p_value:.4e}) is above {alpha}, suggesting no statistically "
        "significant difference between groups."
    )


def compare_distributions(
    legit_series: pd.Series,
    fraud_series: pd.Series,
) -> dict[str, Any]:
    """Compare two distributions using Kolmogorov-Smirnov test.

    Tests whether legitimate and fraudulent transaction values come from
    the same underlying distribution.

    Args:
        legit_series: Values from non-fraud (Class=0) transactions.
        fraud_series: Values from fraud (Class=1) transactions.

    Returns:
        Dict with statistic, p_value, and interpretation.
    """
    statistic, p_value = stats.ks_2samp(legit_series.dropna(), fraud_series.dropna())
    return {
        "test": "kolmogorov_smirnov",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "interpretation": _interpret_pvalue(p_value),
    }


def t_test_amount(df: pd.DataFrame, target_col: str = "Class") -> dict[str, Any]:
    """Perform Welch's t-test on Amount between fraud and non-fraud groups.

    Uses unequal variance (Welch's t-test) since fraud amounts may have
    different variance than legitimate transactions.

    Args:
        df: DataFrame with Amount and target columns.
        target_col: Binary fraud label column name.

    Returns:
        Dict with statistic, p_value, group means, and interpretation.
    """
    legit = df.loc[df[target_col] == 0, "Amount"]
    fraud = df.loc[df[target_col] == 1, "Amount"]
    statistic, p_value = stats.ttest_ind(legit, fraud, equal_var=False)
    return {
        "test": "welch_t_test",
        "statistic": float(statistic),
        "p_value": float(p_value),
        "legit_mean": float(legit.mean()),
        "fraud_mean": float(fraud.mean()),
        "interpretation": _interpret_pvalue(p_value),
    }


def summary_statistics(
    df: pd.DataFrame,
    target_col: str = "Class",
    numeric_cols: list[str] | None = None,
) -> dict[str, Any]:
    """Compute summary statistics per class for numeric columns.

    Args:
        df: Input DataFrame.
        target_col: Binary classification target.
        numeric_cols: Columns to summarize; defaults to Amount and velocity_1h if present.

    Returns:
        Nested dict: {class_label: {column: {count, mean, std, min, max, quartiles}}}.
    """
    if numeric_cols is None:
        numeric_cols = ["Amount"]
        if "velocity_1h" in df.columns:
            numeric_cols.append("velocity_1h")
        if "amount_zscore" in df.columns:
            numeric_cols.append("amount_zscore")

    result: dict[str, Any] = {}
    for class_val in sorted(df[target_col].unique()):
        subset = df.loc[df[target_col] == class_val]
        class_key = "fraud" if class_val == 1 else "legitimate"
        result[class_key] = {}
        for col in numeric_cols:
            if col not in subset.columns:
                continue
            series = subset[col].dropna()
            result[class_key][col] = {
                "count": int(len(series)),
                "mean": float(series.mean()),
                "std": float(series.std()),
                "min": float(series.min()),
                "max": float(series.max()),
                "q25": float(series.quantile(0.25)),
                "q50": float(series.quantile(0.50)),
                "q75": float(series.quantile(0.75)),
            }
    return result


def chi_square_categorical(
    df: pd.DataFrame,
    cat_col: str,
    target_col: str = "Class",
) -> dict[str, Any]:
    """Chi-square test of independence between categorical feature and fraud label.

    Useful for testing whether engineered categorical signals (e.g., time-of-day
    buckets) are associated with fraud occurrence.

    Args:
        df: Input DataFrame.
        cat_col: Categorical column to test.
        target_col: Binary fraud label column.

    Returns:
        Dict with statistic, p_value, degrees of freedom, and interpretation.
    """
    contingency = pd.crosstab(df[cat_col], df[target_col])
    chi2, p_value, dof, _ = stats.chi2_contingency(contingency)
    return {
        "test": "chi_square",
        "feature": cat_col,
        "statistic": float(chi2),
        "p_value": float(p_value),
        "degrees_of_freedom": int(dof),
        "interpretation": _interpret_pvalue(p_value),
    }
