"""Time phrases to a date and time: `parse(text, now)`. The tagger labels the words, `resolve` builds the date."""

from datetime import datetime
from zoneinfo import ZoneInfo

from nlu.shared.words import words
from nlu.time.resolve import Parsed, resolve
from nlu.time.runtime import TimeRuntime

MAX_CHARS = 100  # a time phrase is short
MAX_WORDS = 20

_default: TimeRuntime | None = None


def default_runtime() -> TimeRuntime:
    """The runtime of the process, from the environment."""
    global _default
    if _default is None:
        _default = TimeRuntime.from_env()
    return _default


def parse(text: str, now: datetime, tz: str = "America/Sao_Paulo", runtime: TimeRuntime | None = None) -> Parsed | None:
    """The time of a phrase, or None when it cannot be read. `now` is an aware datetime. Raises ModelUnavailable when the time model is missing.
    The text is never logged."""
    text = text.strip()
    if not text or len(text) > MAX_CHARS:
        return None
    ws = [w for w, _, _ in words(text)]
    if len(ws) > MAX_WORDS:
        return None
    labels = (runtime or default_runtime()).tag(ws)
    return resolve(ws, labels, now.astimezone(ZoneInfo(tz)))
