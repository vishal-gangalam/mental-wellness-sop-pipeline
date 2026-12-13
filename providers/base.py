
from abc import ABC, abstractmethod


class BaseLLMProvider(ABC):
    """
    Abstract interface for all LLM providers.

    Every provider must implement the generate() method.
    """

    @abstractmethod
    def generate(
        self,
        prompt: str,
        system_prompt: str | None = None,
        temperature: float = 0.2,
        max_tokens: int = 3000,
    ) -> str:
        """
        Generate a text response.

        Args:
            prompt: User instruction or input.
            system_prompt: Instructions defining the AI's role.
            temperature: Controls response randomness.
            max_tokens: Maximum response token limit.

        Returns:
            Generated text as a string.
        """
        pass
