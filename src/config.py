"""Application configuration via pydantic-settings."""

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Central configuration loaded from environment variables and .env file."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
    )

    database_url: str = "sqlite:///./risk_platform.db"
    hf_model_name: str = "meta-llama/Llama-3.2-1B-Instruct"
    hf_api_token: str | None = None
    hf_api_timeout: int = 30
    hf_max_new_tokens: int = 512
    model_path: Path = Path("./models/risk_classifier.joblib")
    logistic_model_path: Path = Path("./models/logistic_classifier.joblib")
    metrics_path: Path = Path("./models/metrics.json")
    feature_importance_path: Path = Path("./models/feature_importance.json")
    log_level: str = "INFO"
    api_host: str = "0.0.0.0"
    api_port: int = 8000
    data_raw_path: Path = Path("./data/raw/creditcard.csv")
    data_processed_path: Path = Path("./data/processed/features.parquet")
    random_state: int = 42
    fraud_threshold: float = 0.5


@lru_cache
def get_settings() -> Settings:
    """Return cached settings singleton."""
    return Settings()


def validate_llm_config() -> None:
    """Validate Hugging Face API configuration.

    Raises:
        RuntimeError: If HF_API_TOKEN is missing or empty.
    """
    settings = get_settings()
    if not settings.hf_api_token or not settings.hf_api_token.strip():
        raise RuntimeError(
            "HF_API_TOKEN is required. Get a free token at "
            "https://huggingface.co/settings/tokens"
        )
