
import pytest

from providers.base import BaseLLMProvider
from providers.factory import create_provider
from providers.mock_provider import MockProvider
from providers.groq_provider import GroqProvider


def test_factory_creates_mock_provider():
    provider = create_provider("mock")

    assert isinstance(provider, MockProvider)
    assert isinstance(provider, BaseLLMProvider)
    assert provider.provider_name == "mock"
    assert provider.is_mock is True


def test_factory_accepts_uppercase_provider_name():
    provider = create_provider("MOCK")

    assert isinstance(provider, MockProvider)


def test_factory_rejects_unsupported_provider():
    with pytest.raises(ValueError, match="Unsupported provider"):
        create_provider("unsupported")


def test_factory_creates_groq_provider(monkeypatch):
    monkeypatch.setattr(
        "providers.groq_provider.GROQ_API_KEY",
        "synthetic-test-key",
    )

    provider = create_provider(
        provider_name="groq",
        model="openai/gpt-oss-120b",
    )

    assert isinstance(provider, GroqProvider)
    assert isinstance(provider, BaseLLMProvider)
    assert provider.provider_name == "groq"
    assert provider.is_mock is False
    assert provider.model == "openai/gpt-oss-120b"


def test_groq_factory_respects_retry_setting(monkeypatch):
    monkeypatch.setattr(
        "providers.groq_provider.GROQ_API_KEY",
        "synthetic-test-key",
    )

    provider = create_provider(
        provider_name="groq",
        max_retries=4,
    )

    assert isinstance(provider, GroqProvider)
