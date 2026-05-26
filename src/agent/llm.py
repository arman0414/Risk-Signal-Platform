"""Hugging Face Inference API client for investigation agent."""

from functools import lru_cache

from huggingface_hub import InferenceClient
from huggingface_hub.errors import HfHubHTTPError
from loguru import logger
from tenacity import retry, retry_if_exception_type, stop_after_attempt, wait_exponential

from src.config import get_settings


@lru_cache
def get_llm_client() -> InferenceClient:
    """Create cached Hugging Face Inference API client.

    Returns:
        Configured InferenceClient for chat completion.

    Raises:
        RuntimeError: If HF_API_TOKEN is missing or placeholder.
    """
    settings = get_settings()
    if not settings.hf_api_token or settings.hf_api_token == "your_token_here":
        raise RuntimeError(
            "HF_API_TOKEN is required. Get a free token at "
            "https://huggingface.co/settings/tokens"
        )
    logger.info("Using Hugging Face Inference API model: {}", settings.hf_model_name)
    return InferenceClient(
        model=settings.hf_model_name,
        token=settings.hf_api_token,
        timeout=settings.hf_api_timeout,
    )


def reset_llm_client() -> None:
    """Clear cached Inference API client (for testing)."""
    get_llm_client.cache_clear()


@retry(
    stop=stop_after_attempt(3),
    wait=wait_exponential(multiplier=1, min=2, max=10),
    retry=retry_if_exception_type((HfHubHTTPError, TimeoutError)),
    reraise=True,
)
def generate(prompt: str, max_new_tokens: int | None = None) -> str:
    """Generate text using Hugging Face Inference API chat_completion.

    Modern instruct models (Mistral, Llama, etc.) are served via the
    conversational/chat endpoint rather than legacy text_generation.

    Args:
        prompt: User prompt containing investigation context and JSON schema.
        max_new_tokens: Maximum tokens to generate; defaults to settings value.

    Returns:
        Assistant message content from the model.
    """
    settings = get_settings()
    client = get_llm_client()
    response = client.chat_completion(
        messages=[
            {
                "role": "system",
                "content": (
                    "You are a fraud investigation analyst. "
                    "Respond ONLY with the JSON object requested by the user. "
                    "Do not include markdown code fences or any preamble."
                ),
            },
            {"role": "user", "content": prompt},
        ],
        max_tokens=max_new_tokens or settings.hf_max_new_tokens,
        temperature=0.2,
    )
    content = response.choices[0].message.content
    if not content:
        raise RuntimeError("HF Inference API returned empty assistant content")
    return content
