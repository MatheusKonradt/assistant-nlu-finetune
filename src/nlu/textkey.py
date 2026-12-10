"""The key of a text: no accents, lower case, single spaces. Two texts with the same key are the same training example."""

import re
import unicodedata


def fold(text: str) -> str:
    """No accents, lower case."""
    decomposed = unicodedata.normalize("NFD", str(text))
    stripped = "".join(c for c in decomposed if not "̀" <= c <= "ͯ")
    return unicodedata.normalize("NFC", stripped).lower()


def text_key(text: str) -> str:
    return re.sub(r"\s+", " ", fold(text)).strip()
