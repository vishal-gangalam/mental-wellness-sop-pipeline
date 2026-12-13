
import re


class TextCleaner:
    """
    Cleans extracted document text before chunking and indexing.
    Does not rewrite or summarize the source content.
    """

    def clean(self, text: str) -> str:
        if not isinstance(text, str):
            raise TypeError("Input text must be a string.")

        if not text.strip():
            raise ValueError("Input text cannot be empty.")

        # Normalize Windows and old-style line endings.
        text = text.replace("\r\n", "\n").replace("\r", "\n")

        # Replace tabs and repeated spaces with a single space.
        text = re.sub(r"[ \t]+", " ", text)

        # Remove spaces at the beginning and end of each line.
        lines = [line.strip() for line in text.split("\n")]

        # Keep paragraph separation, but remove excessive blank lines.
        cleaned_text = "\n".join(lines)
        cleaned_text = re.sub(r"\n{3,}", "\n\n", cleaned_text)

        return cleaned_text.strip()
