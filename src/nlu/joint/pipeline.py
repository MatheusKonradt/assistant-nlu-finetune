"""The pipeline of the joint model: one run of the model for a text gives the intent, the slots and the split scores.

    intent -> (not "other") slots, with the mask of the intent -> rules
           -> ("other")     split -> cut the sentence -> each part: one run, then the same steps

`classify` is the one function that the service, the bench, the tests and the sweep call. It has no web code and no backbase code.
"""

import time
from dataclasses import dataclass, field

import numpy as np

from nlu.joint.labels import INTENTS, LABELS, allowed
from nlu.joint.rules import apply_rules, split_commands
from nlu.joint.runtime import ENGINE, Runtime
from nlu.shared.tokenizer import Encoded, encode_words
from nlu.shared.words import Span, decode, words

THRESHOLD = 0.5  # a message is "classified" (handled by the app) from this confidence up

_MASKS = {i: np.where(allowed(i), 0.0, -np.inf) for i in INTENTS}


@dataclass
class Result:
    intent: str
    confidence: float | None  # softmax of the top intent score; None when the text cannot run
    spans: list[Span]
    missing: list[str]
    commands: list[tuple[str, list[Span], list[str]]] | None = None  # (intent, spans, missing) for each command of a sentence with several
    truncated: bool = False
    device: str | None = None
    runs: int = 0
    failures: list[dict] = field(default_factory=list)
    ms: dict = field(default_factory=lambda: {"model": 0.0, "total": 0.0})


def _word_labels(n_words: int, word_map: list[int | None], scores: np.ndarray, mask: np.ndarray | float = 0.0) -> list[int]:
    """One label id per word: the best allowed label of its first word piece."""
    best = (scores + mask).argmax(-1)
    ids, seen = [0] * n_words, set()
    for j, w in enumerate(word_map):
        if w is not None and w not in seen:
            seen.add(w)
            ids[w] = int(best[j])
    return ids


class _Text:
    """A text prepared for the model: its words and word pieces."""

    def __init__(self, text: str):
        self.text = text
        self.ws = words(text)
        self.enc: Encoded = encode_words([w for w, _, _ in self.ws])

    @property
    def cannot_run(self) -> bool:
        """No word piece, or more pieces than the model sees: a partial result could write wrong data."""
        return self.enc.empty or self.enc.truncated


def _command(p: _Text, out) -> tuple[str, float, list[Span], list[str]]:
    z = out.intent
    e = np.exp(z - z.max())
    e /= e.sum()
    intent = INTENTS[int(e.argmax())]
    spans: list[Span] = []
    missing: list[str] = []
    if intent != "other":
        ids = _word_labels(len(p.ws), p.enc.word_map, out.slots, _MASKS[intent])
        intent, spans, missing = apply_rules(p.text, intent, decode(p.text, [LABELS[i] for i in ids]))
    return intent, float(e.max()), spans, missing


def _starts(p: _Text, out) -> list[int]:
    """The chars where the split head says that a command starts."""
    return [w[1] for w, i in zip(p.ws, _word_labels(len(p.ws), p.enc.word_map, out.split)) if i == 1]


def classify(text: str, runtime: Runtime | None = None) -> Result:
    """Classify a text. Raises ModelUnavailable when no device can run the model.

    `commands` is None, except when the intent is "other" and the split head finds two or more commands.
    A text with no word piece, or cut at 64 pieces, is "other" with no confidence and no run; `truncated` tells which of the two.
    """
    rt = runtime or default_runtime()
    t0 = time.perf_counter()
    state = {"model": 0.0, "runs": 0, "device": None, "failures": []}

    def run(p: _Text):
        t = time.perf_counter()
        out = rt.run(p.enc.ids)
        state["model"] += (time.perf_counter() - t) * 1000
        state["runs"] += 1
        state["device"] = state["device"] or out.device
        state["failures"].extend(out.failures)
        return out

    p = _Text(text)
    if p.cannot_run:
        return Result("other", None, [], [], truncated=p.enc.truncated)
    out = run(p)
    intent, conf, spans, missing = _command(p, out)
    commands = None
    if intent == "other":

        def run_part(part: str):
            q = _Text(part)
            if q.cannot_run:
                return "other", [], []
            i, _, s, m = _command(q, run(q))
            return i, s, m

        commands = split_commands(text, _starts(p, out), run_part)
    total = (time.perf_counter() - t0) * 1000
    return Result(intent, conf, spans, missing, commands=commands, device=state["device"], runs=state["runs"], failures=state["failures"], ms={"model": state["model"], "total": total})


def split_starts(text: str, runtime: Runtime | None = None) -> list[int]:
    """The chars where the split head marks a command start, from one run on the whole text (for the bench of the split head)."""
    p = _Text(text)
    if p.cannot_run:
        return []
    return _starts(p, (runtime or default_runtime()).run(p.enc.ids))


def status_of(r: Result) -> str:
    """The status a chat gets: classified (the app handles it) or fallback (a bigger model, or a person, handles it)."""
    ok = r.commands is None and r.intent != "other" and r.confidence is not None and r.confidence >= THRESHOLD
    return "classified" if ok else "fallback"


def _u16(text: str, i: int) -> int:
    """The offset of char i (a Python code point index) in UTF-16 code units, the unit of a JavaScript string."""
    return len(text[:i].encode("utf-16-le")) // 2


def describe(text: str, r: Result) -> dict:
    """The JSON for chat.slots. Offsets are in UTF-16 code units (JavaScript `String.slice`), not Python code points."""

    def slots(spans: list[Span]) -> list[dict]:
        return [{"type": k, "text": text[a:b], "start": _u16(text, a), "end": _u16(text, b)} for k, a, b in spans]

    out = {"engine": ENGINE, "device": r.device, "slots": slots(r.spans), "missing": r.missing}
    if r.commands:
        out["commands"] = [{"intent": i, "slots": slots(s), "missing": m} for i, s, m in r.commands]
    out["truncated"] = r.truncated
    return out


_default: Runtime | None = None


def default_runtime() -> Runtime:
    """The runtime of the process, from the environment. The server makes its own and passes it."""
    global _default
    if _default is None:
        _default = Runtime.from_env()
    return _default
