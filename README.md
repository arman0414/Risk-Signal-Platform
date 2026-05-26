# Intelligent Risk Signal Investigation Platform

> End-to-end credit card fraud detection combining classical ML, statistical validation, and LLM-powered investigation.

![Python 3.11+](https://img.shields.io/badge/python-3.11+-blue.svg)
![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)
![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)

![Dashboard Overview](docs/screenshots/dashboard.png)

## Overview

The Risk Signal Platform is a production-defensible fraud detection system built on the [Kaggle Credit Card Fraud Detection dataset](https://www.kaggle.com/datasets/mlg-ulb/creditcardfraud) (284,807 transactions). It engineers interpretable risk signals from raw transaction data, validates them with SciPy hypothesis testing, trains scikit-learn classifiers with class-imbalance handling, and exposes real-time scoring via FastAPI.

When a transaction is flagged, an LLM-powered investigation agent queries supporting data through structured tools — transaction details, device fingerprint history, risk signal breakdowns, and population statistics — then calls the **Hugging Face Inference API** to produce a structured investigation summary with a recommended action (approve, decline, review, or escalate).

A Streamlit dashboard provides visual exploration of model performance, feature importance, statistical test results, and live agent investigations.

## Architecture

```mermaid
flowchart LR
    A[Kaggle Dataset] --> B[Feature Engineering]
    B --> C[Statistical Validation]
    B --> D[ML Training]
    D --> E[Model Artifacts]
    E --> F[FastAPI Scoring]
    F --> G[PostgreSQL]
    G --> H[LLM Investigation Agent]
    H --> I[Streamlit Dashboard]
    F --> I
    C --> I
```

**Data flow:** Raw CSV → engineered risk signals → stratified train/test split → Logistic Regression + Random Forest → persisted joblib models → API scoring → flagged transactions stored in DB → agent investigates via LangChain tools → dashboard visualizes everything.

## Key Features

- **Engineered risk signals** — velocity, amount z-scores, time-of-day flags, PCA interaction ratios, device fingerprint proxies
- **Statistical validation** — Kolmogorov-Smirnov, Welch's t-test, chi-square tests with plain-English interpretations
- **LLM-powered investigation agent** — LangChain agent with 4 DB-query tools, structured output with deterministic fallback
- **Real-time scoring API** — FastAPI with OpenAPI docs at `/docs`
- **Visual dashboard** — Streamlit tabs for overview, risk signals, statistical tests, and agent investigations

## Tech Stack

| Layer | Technology |
|-------|-----------|
| ML | scikit-learn (Logistic Regression, Random Forest) |
| Statistics | SciPy |
| API | FastAPI + Pydantic v2 |
| Database | PostgreSQL / SQLite (SQLAlchemy ORM) |
| Agent | LangChain tools + Hugging Face Inference API |
| Dashboard | Streamlit |
| Testing | pytest |
| Deployment | Docker + docker-compose |
| Linting | ruff + black |

## Quick Start

```bash
make install          # Install dependencies
make download         # Show Kaggle download instructions
make train            # Train models (requires creditcard.csv)
make seed && make api # Seed DB and start API at localhost:8000
```

## Detailed Setup

### 1. Clone and install

```bash
git clone <repo-url>
cd risk-signal-platform
python -m venv .venv && source .venv/bin/activate
make install
cp .env.example .env
```

### 2. Download the Kaggle dataset

The dataset requires Kaggle credentials (~150 MB):

```bash
make download   # Prints full instructions

# With Kaggle CLI configured:
kaggle datasets download -d mlg-ulb/creditcardfraud -p data/raw/
unzip data/raw/creditcardfraud.zip -d data/raw/
```

Verify `data/raw/creditcard.csv` exists with 284,807 rows.

### 3. Get a free Hugging Face API token

1. Create a free account at https://huggingface.co/join
2. Go to https://huggingface.co/settings/tokens
3. Create a new token with "Read" scope
4. Copy it into your `.env` file as `HF_API_TOKEN=hf_xxx...`

The default model is `meta-llama/Llama-3.2-1B-Instruct` (free tier, HF Inference API chat endpoint).

### 4. Train models

```bash
make train
```

This engineers features, trains Logistic Regression and Random Forest, and saves artifacts to `models/`.

### 5. Seed database and run services

```bash
make seed       # 50 sample flagged transactions
make api        # http://localhost:8000/docs
make dashboard  # http://localhost:8501
```

For the dashboard's **Investigation Agent** tab to call the LLM, ensure `HF_API_TOKEN` is set in `.env`.

## Project Structure

```
risk-signal-platform/
├── src/
│   ├── config.py              # pydantic-settings configuration
│   ├── data/                  # loader, feature engineering, splits
│   ├── stats/                 # SciPy hypothesis tests
│   ├── ml/                    # train, predict, evaluation
│   ├── db/                    # SQLAlchemy models, session, seed
│   ├── agent/                 # LLM wrapper, tools, investigator
│   ├── api/                   # FastAPI routes and schemas
│   └── dashboard/             # Streamlit app
├── tests/                     # pytest suite
├── scripts/                   # train, seed, download CLI
├── notebooks/                 # EDA walkthrough
├── models/                    # trained artifacts (gitignored)
└── data/                      # raw/processed data (gitignored)
```

## Engineered Risk Signals

| Signal | Description | Rationale |
|--------|-------------|-----------|
| `velocity_1h` | Transaction count in same 1-hour time bucket | High velocity indicates burst fraud patterns |
| `amount_zscore` | Z-score of Amount within time-bucket segment | Flags amounts anomalous for the segment |
| `time_of_day_bucket` | Hour-of-day (0-23) from Time column | Fraud often clusters at unusual hours |
| `unusual_hour_flag` | Binary flag for hours outside 6am-10pm | Simplifies time anomaly for ML and chi-square tests |
| `amount_pca_ratio` | Amount / mean(\|V1-V5\|) | Captures unusual transaction shape vs amount |
| `device_fingerprint_hash` | MD5 hash of (V14, V17, V12) | Top Kaggle discriminators as pseudo-device ID |

## Statistical Methods

| Method | Purpose | SciPy Function |
|--------|---------|----------------|
| Kolmogorov-Smirnov | Compare feature distributions (fraud vs legit) | `scipy.stats.ks_2samp` |
| Welch's t-test | Test Amount mean difference | `scipy.stats.ttest_ind(equal_var=False)` |
| Chi-square | Test categorical signal vs fraud association | `scipy.stats.chi2_contingency` |
| Summary statistics | Per-class descriptive stats | pandas quantiles |

## Agent Architecture

The investigation agent uses **4 LangChain tools** (called deterministically, not via LLM routing):

1. `get_transaction_details` — full transaction record from DB
2. `get_transaction_history` — prior activity for device fingerprint
3. `get_risk_signal_breakdown` — which signals triggered and their values
4. `get_population_stats` — dataset-wide statistics for a feature

The agent uses a **deterministic tool-calling pattern**: it gathers transaction details, history, risk-signal breakdown, and population statistics via direct DB queries (LangChain tools), then assembles a structured context for the LLM. The LLM produces a JSON-formatted investigation report via the **Hugging Face Inference API** (`huggingface_hub.InferenceClient`). If the LLM output cannot be parsed, the system falls back to a rule-based investigation summary derived from the triggered risk signals — ensuring graceful degradation when the LLM is unavailable or rate-limited.

**Decision flow:** Transaction flagged → deterministic tool calls gather evidence → context assembled → HF Inference API generates JSON report → parser extracts structured output → result persisted to `InvestigationCase`.

Pass `use_llm=false` to skip the HF API and use rule-based investigation only.

### Reliability

The investigation pipeline degrades gracefully in three layers:

1. **Primary:** HF Inference API returns JSON → parsed into structured output
2. **Parse fallback:** Regex extraction from free-form LLM text
3. **Rule-based fallback:** Triggered risk signals + model score determine action (used when LLM is down, rate-limited, or output is unparseable)

This means investigations always return a valid result — LLM failures never block the workflow.

## API Reference

### Health check

```bash
curl http://localhost:8000/health
```

### Score a transaction

```bash
curl -X POST http://localhost:8000/score \
  -H "Content-Type: application/json" \
  -d '{"features": {"Amount": 150.0, "Time": 3600.0}}'
```

### Investigate a flagged transaction

```bash
curl -X POST http://localhost:8000/investigate/{transaction_id}
```

### List flagged transactions

```bash
curl "http://localhost:8000/transactions/flagged?page=1&page_size=20"
```

### Population statistics

```bash
curl http://localhost:8000/stats/summary
```

Full interactive docs: http://localhost:8000/docs

## Screenshots

| Overview | Risk Signals | Statistical Tests | Investigation Agent | API Docs |
|----------|-------------|-------------------|--------------------|---------| 
| ![Overview](docs/screenshots/dashboard.png) | ![Signals](docs/screenshots/risk_signals.png) | ![Stats](docs/screenshots/statistical_tests.png) | ![Agent](docs/screenshots/investigation.png) | ![API](docs/screenshots/api_docs.png) |

> Placeholder paths — capture screenshots after running the dashboard and API.

## Testing

```bash
make test                    # Run full test suite with coverage
pytest tests/test_features.py -v   # Single module
```

Tests cover feature engineering, statistical functions, ML training/prediction, agent tools, and API endpoints. LLM inference is mocked in tests (`unittest.mock.patch` on `generate()`); rule-based fallback is tested directly.

Target: 70%+ coverage on `src/data`, `src/stats`, `src/ml`, `src/api`.

## Deployment

```bash
make docker-up    # Starts postgres, api, dashboard
make docker-down  # Tear down
```

Services:
- **API:** http://localhost:8000
- **Dashboard:** http://localhost:8501
- **PostgreSQL:** localhost:5432

## Future Work

- Live deployment with CI/CD (GitHub Actions)
- Additional LLM providers (Ollama, OpenAI-compatible endpoints)
- Real-time streaming scoring (Kafka/Redis)
- SHAP-based explainability for individual predictions
- Alembic migrations for schema versioning
- Rate limiting and authentication on API endpoints

## License

MIT
