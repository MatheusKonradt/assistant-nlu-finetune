"""Words, BIO labels and span decoding. Offsets are in Python code points (str indexes); `describe` converts them to UTF-16 units."""

import re

WORD = re.compile(r"\w+|[^\w\s]")

Span = tuple[str, int, int]  # slot type, first char, end char (excluded)


def words(text: str) -> list[tuple[str, int, int]]:
    """Words and single punctuation marks, with their char offsets."""
    return [(m.group(), m.start(), m.end()) for m in WORD.finditer(text)]


def bio(text: str, spans: list[Span]) -> list[str]:
    """One BIO label per word. A word that only partly overlaps a span is a labeling error."""
    ws = words(text)
    labels = ["O"] * len(ws)
    for kind, a, b in spans:
        inside = [i for i, (_, s, e) in enumerate(ws) if s < b and e > a]
        if not inside:
            raise ValueError(f"span {kind} {text[a:b]!r} covers no word in {text!r}")
        for i in inside:
            _, s, e = ws[i]
            if s < a or e > b:
                raise ValueError(f"span {kind} {text[a:b]!r} cuts the word {ws[i][0]!r} in {text!r}")
            if labels[i] != "O":
                raise ValueError(f"spans overlap on {ws[i][0]!r} in {text!r}")
        labels[inside[0]] = f"B-{kind}"
        for i in inside[1:]:
            labels[i] = f"I-{kind}"
    return labels


def decode(text: str, labels: list[str]) -> list[Span]:
    """BIO labels to spans. An I- that does not continue a span of its type starts a new span."""
    ws = words(text)
    spans: list[Span] = []
    cur: list | None = None  # [type, start, end]
    for (_, s, e), label in zip(ws, labels):
        if label == "O":
            cur = None
            continue
        tag, kind = label.split("-", 1)
        if tag == "I" and cur is not None and cur[0] == kind:
            cur[2] = e
        else:
            cur = [kind, s, e]
            spans.append(cur)  # type: ignore[arg-type]
    return [(k, a, b) for k, a, b in spans]


def locate(text: str, slots: list[tuple[str, str]]) -> list[Span]:
    """Char spans from (type, value) pairs written in order of appearance. Raises when a value is missing."""
    spans: list[Span] = []
    cursor = 0
    for kind, value in slots:
        a = text.find(value, cursor)
        if a < 0:
            raise ValueError(f"{kind} {value!r} not found after char {cursor} in {text!r}")
        spans.append((kind, a, a + len(value)))
        cursor = a + len(value)
    return spans


def show(text: str, spans: list[Span]) -> str:
    return " | ".join(f"{k}={text[a:b]}" for k, a, b in spans) or "(no slots)"
