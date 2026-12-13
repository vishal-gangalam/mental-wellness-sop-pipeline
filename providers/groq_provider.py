
import logging

from groq import (
    Groq,
    APIConnectionError,
    APIStatusError,
    APIError,
    RateLimitError,
)

from config.settings import GROQ_API_KEY, GROQ_MODEL

from providers.base import BaseLLMProvider


logger = logging.getLogger(__name__)


class GroqProviderError(RuntimeError):
    """Raised when the Groq provider cannot complete a request."""


class GroqProvider(BaseLLMProvider):
    """
    Actual LLM provider using the Groq API.

    Implements the same interface as MockProvider.
    """

    def __init__(
        self,
        api_key: str | None = None,
        model: str | None = None,
        timeout: float = 30.0,
        max_retries: int = 2,
    ):

        # Use explicitly supplied values or application settings.
        self.api_key = api_key or GROQ_API_KEY
        self.model = model or GROQ_MODEL

        if not self.api_key:
            raise ValueError(
                "GROQ_API_KEY is required to initialize GroqProvider."
            )

        if not self.model:
            raise ValueError("Groq model cannot be empty.")

        if timeout <= 0:
            raise ValueError("Timeout must be positive.")

        if max_retries < 0:
            raise ValueError("max_retries cannot be negative.")

        self.provider_name = "groq"
        self.is_mock = False

        # Initialize the official Groq client.
        self.client = Groq(
            api_key=self.api_key,
            timeout=timeout,
            max_retries=max_retries,
        )

    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 3000,
    ) -> str:
        """
        Send a prompt to Groq and return generated text.
        """

        if not isinstance(prompt, str) or not prompt.strip():
            raise ValueError("Prompt cannot be empty.")

        if not 0 <= temperature <= 2:
            raise ValueError("Temperature must be between 0 and 2.")

        if max_tokens < 1:
            raise ValueError("max_tokens must be positive.")

        messages = []

        if system_prompt and system_prompt.strip():
            messages.append({
                "role": "system",
                "content": system_prompt,
            })

        messages.append({
            "role": "user",
            "content": prompt,
        })

        try:

            response = self.client.chat.completions.create(
                model=self.model,
                messages=messages,
                temperature=temperature,
                max_completion_tokens=max_tokens,
            )

            if not response.choices:
                raise GroqProviderError(
                    "Groq returned an empty response."
                )

            content = response.choices[0].message.content

            if not content or not content.strip():
                raise GroqProviderError(
                    "Groq returned empty generated content."
                )

            return content.strip()

        except RateLimitError as error:

            logger.warning("Groq rate limit reached.")

            raise GroqProviderError(
                "Groq rate limit reached. Try again later."
            ) from error

        except APIConnectionError as error:

            logger.error("Unable to connect to Groq API.")

            raise GroqProviderError(
                "Could not connect to Groq API."
            ) from error

        except APIStatusError as error:

            status_code = error.status_code

            logger.error(
                "Groq API returned HTTP status %s.",
                status_code,
            )

            raise GroqProviderError(
                f"Groq API request failed with status {status_code}."
            ) from error

        except APIError as error:

            logger.error("Groq API request failed.")

            raise GroqProviderError(
                "An unexpected Groq API error occurred."
            ) from error

        except GroqProviderError:
            raise
