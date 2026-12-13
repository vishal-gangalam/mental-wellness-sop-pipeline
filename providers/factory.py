
"""Factory for initializing supported LLM providers."""

from providers.base import BaseLLMProvider
from providers.mock_provider import MockProvider
from providers.groq_provider import GroqProvider


def create_provider(
    provider_name: str = "mock",
    model: str | None = None,
    max_retries: int = 2,
) -> BaseLLMProvider:
    """Create and return the requested LLM provider."""

    normalized_name = provider_name.strip().lower()

    if normalized_name == "mock":
        return MockProvider()

    if normalized_name == "groq":
        return GroqProvider(
            model=model,
            max_retries=max_retries,
        )

    raise ValueError(
        f"Unsupported provider: {provider_name}. "
        "Supported providers: mock, groq."
    )
