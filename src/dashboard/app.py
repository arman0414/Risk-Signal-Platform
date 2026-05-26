"""Streamlit dashboard for Risk Signal Platform."""

import json
from pathlib import Path

import pandas as pd
import requests
import streamlit as st

API_BASE = "http://localhost:8001"
PROCESSED_PATH = Path("./data/processed/features.parquet")
METRICS_PATH = Path("./models/metrics.json")
IMPORTANCE_PATH = Path("./models/feature_importance.json")


def _api_get(path: str) -> dict | list | None:
    """GET request to API with error handling."""
    try:
        resp = requests.get(f"{API_BASE}{path}", timeout=5)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def _api_post(path: str, use_llm: bool = False) -> dict | None:
    """POST request to API."""
    try:
        resp = requests.post(f"{API_BASE}{path}?use_llm={use_llm}", timeout=30)
        resp.raise_for_status()
        return resp.json()
    except requests.RequestException:
        return None


def _signal_distribution_chart(df: pd.DataFrame, signal: str) -> pd.DataFrame:
    """Build summary stats DataFrame comparing fraud vs legitimate signal distributions."""
    legit = df.loc[df["Class"] == 0, signal].dropna()
    fraud = df.loc[df["Class"] == 1, signal].dropna()
    legit_sample = legit.sample(min(5000, len(legit)), random_state=42)
    summary = pd.DataFrame(
        {"Legitimate": legit_sample.describe(), "Fraud": fraud.describe()}
    )
    return summary.loc[["mean", "50%", "max"]]


st.set_page_config(page_title="Risk Signal Platform", page_icon="🔍", layout="wide")
st.title("🔍 Intelligent Risk Signal Investigation Platform")
st.caption("Credit card fraud detection with ML, statistical analysis, and LLM investigation")

tab1, tab2, tab3, tab4 = st.tabs(
    ["Overview", "Risk Signals", "Statistical Tests", "Investigation Agent"]
)

with tab1:
    try:
        st.subheader("Platform Overview")
        stats = _api_get("/stats/summary")
        flagged = _api_get("/transactions/flagged?page=1&page_size=1")

        col1, col2, col3 = st.columns(3)
        if stats and "statistics" in stats and "total_transactions" in stats["statistics"]:
            s = stats["statistics"]
            col1.metric("Total Transactions", f"{s['total_transactions']:,}")
            col2.metric("Flagged (Fraud)", f"{s.get('fraud_count', 0):,}")
            col3.metric("Fraud Rate", f"{s.get('fraud_rate', 0):.4%}")
        else:
            col1.metric("Total Transactions", "N/A — run make train")
            col2.metric("Flagged Count", flagged.get("total", 0) if flagged else "N/A")
            col3.metric("Fraud Rate", "N/A")

        if METRICS_PATH.exists():
            with open(METRICS_PATH) as f:
                metrics = json.load(f)
            st.subheader("Model Performance (Random Forest)")
            rf = metrics.get("random_forest", {})
            st.dataframe(
                pd.DataFrame(
                    {
                        "Metric": ["Precision", "Recall", "F1", "ROC-AUC", "PR-AUC"],
                        "Value": [
                            rf.get("precision", 0),
                            rf.get("recall", 0),
                            rf.get("f1", 0),
                            rf.get("roc_auc", 0),
                            rf.get("pr_auc", 0),
                        ],
                    }
                ),
                hide_index=True,
            )
    except (ValueError, KeyError, json.JSONDecodeError) as e:
        st.warning(f"Could not render overview: {e}")

with tab2:
    try:
        st.subheader("Feature Importance & Signal Distributions")
        if IMPORTANCE_PATH.exists():
            with open(IMPORTANCE_PATH) as f:
                importance = json.load(f)
            top_items = sorted(importance.items(), key=lambda x: x[1], reverse=True)[:15]
            importance_df = pd.DataFrame(top_items, columns=["feature", "importance"])
            st.bar_chart(importance_df.set_index("feature")["importance"])
        else:
            st.info("Run `make train` to generate feature importance.")

        if PROCESSED_PATH.exists():
            df = pd.read_parquet(PROCESSED_PATH)
            signal = st.selectbox(
                "Engineered signal",
                ["velocity_1h", "amount_zscore", "amount_pca_ratio", "Amount"],
            )
            if signal in df.columns:
                chart_df = _signal_distribution_chart(df, signal)
                st.caption(
                    f"Comparing {signal} summary stats "
                    f"(Legitimate: up to 5,000 samples, Fraud: {int((df['Class'] == 1).sum()):,} samples)"
                )
                st.line_chart(chart_df)
            else:
                st.warning(f"Signal column '{signal}' not found in processed data.")
        else:
            st.info("Run `make train` to generate processed features.")
    except (ValueError, KeyError) as e:
        st.warning(f"Could not render risk signals chart: {e}")

with tab3:
    try:
        st.subheader("Statistical Test Results")
        stats = _api_get("/stats/summary")
        if stats and "statistics" in stats:
            s = stats["statistics"]
            for key in [
                "amount_ks_test",
                "amount_t_test",
                "time_of_day_chi_square",
                "velocity_ks_test",
            ]:
                if key in s:
                    test = s[key]
                    st.markdown(f"**{key.replace('_', ' ').title()}**")
                    st.json(test)
                    st.caption(test.get("interpretation", ""))
        else:
            st.info("Start API (`make api`) and train data (`make train`) for statistical results.")
    except (ValueError, KeyError) as e:
        st.warning(f"Could not render statistical tests: {e}")

with tab4:
    try:
        st.subheader("LLM Investigation Agent")
        flagged = _api_get("/transactions/flagged?page=1&page_size=50")
        if flagged and flagged.get("items"):
            options = {
                f"{t['id'][:8]}... (score: {t['predicted_risk_score']:.2f})": t["id"]
                for t in flagged["items"]
            }
            selected = st.selectbox("Select flagged transaction", list(options.keys()))
            txn_id = options[selected]
            use_llm = st.checkbox("Use HF Inference API", value=True)
            if st.button("Investigate"):
                with st.spinner("Running investigation..."):
                    result = _api_post(f"/investigate/{txn_id}", use_llm=use_llm)
                if result:
                    st.success(
                        f"Recommended: **{result['recommended_action'].upper()}** "
                        f"(confidence: {result['confidence']})"
                    )
                    st.write(result["summary"])
                    st.markdown("**Risk Factors:**")
                    for rf in result["risk_factors"]:
                        st.markdown(f"- {rf}")
                    st.markdown("**Reasoning:**")
                    st.write(result["reasoning"])
                else:
                    st.error("Investigation failed. Is the API running?")
        else:
            st.info("Run `make seed` to populate flagged transactions, then start API.")
    except (ValueError, KeyError) as e:
        st.warning(f"Could not render investigation agent: {e}")
