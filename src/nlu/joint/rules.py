"""Rules on top of the model heads: reminders, notes, and the cut of a sentence with several commands."""

import re

from nlu.shared.words import Span, words

# The words that open a note: "uma nota", "um post-it", "no quadro", "anota que". What follows is the text of the note.
_NOUN = r"\b(?:nota|post-?it|recado)\b(?:\s+(?:no|na)\s+(?:quadro|mural))?"
_PLACE = r"\b(?:no|na)\s+(?:quadro|mural)\b"
_VERB = r"\b(?:anota|anote|escreve|escreva|registra|registre)(?=\s+que\b|\s*:)"
_OPENER = r"(?:\s*:|\s+(?:que|com|dizendo|falando|escrito)\b)?"  # the mark or word between the trigger and the text
NOTE_TRIGGER = re.compile(rf"(?:{_NOUN}|{_PLACE}|{_VERB}){_OPENER}", re.IGNORECASE)


def apply_rules(text: str, intent: str, spans: list[Span]) -> tuple[str, list[Span], list[str]]:
    """Rules on top of the two models. Gives (intent, spans, missing): `missing` lists the slots that the app must ask for.

    - A reminder with no slot at all is not a reminder ("me chama de João"): it becomes "other".
    - A reminder with a task and no time stays a reminder, and the time is missing. A reminder with only a time is complete.
    - A note is everything after the trigger ("cria uma nota:", "cola um post-it com", "anota no quadro que"), so the model cannot
      cut it or lose its first word. With no trigger, the model's note spans are made into one. With no text, the text is missing.
    """
    kinds = {k for k, _, _ in spans}
    if intent == "set_reminder":
        if not kinds:
            return "other", [], []
        return intent, spans, [] if "TIME" in kinds else ["TIME"]
    if intent == "create_note":
        trigger = NOTE_TRIGGER.search(text)
        if trigger:
            start, end = trigger.end(), len(text.rstrip())
            while start < end and text[start].isspace():
                start += 1
            return (intent, [("NOTE", start, end)], []) if start < end else (intent, [], ["NOTE"])
        notes = [(a, b) for k, a, b in spans if k == "NOTE"]
        return (intent, [("NOTE", min(a for a, _ in notes), max(b for _, b in notes))], []) if notes else (intent, [], ["NOTE"])
    return intent, spans, []


# --- several commands in one sentence ---------------------------------------------------------------------------------

_LEADING_JOINERS = {"e", "aí", "também", "ainda"}  # "depois" is not here: it can start a time ("depois de amanhã me lembra de ...")
_TRAILING_JOINERS = _LEADING_JOINERS | {"depois"}  # ", depois" at the end of the first part is a joiner


def _trim(text: str, a: int, b: int) -> tuple[int, int] | None:
    """The span a..b without joiners ("e", ", depois") and commas at its two ends. None when nothing is left."""
    ws = [(w, s + a, e + a) for w, s, e in words(text[a:b])]
    while ws and (ws[0][0] == "," or ws[0][0].lower() in _LEADING_JOINERS):
        ws.pop(0)
    while ws and (ws[-1][0] == "," or ws[-1][0].lower() in _TRAILING_JOINERS):
        ws.pop()
    return (ws[0][1], ws[-1][2]) if ws else None


def cut(text: str, starts: list[int]) -> list[tuple[int, int]]:
    """The parts of a sentence, one per command. `starts` are the chars where the split model marked a command start."""
    bounds = sorted(set(starts))
    parts = (_trim(text, s, bounds[i + 1] if i + 1 < len(bounds) else len(text)) for i, s in enumerate(bounds))
    return [p for p in parts if p]


def split_commands(text: str, starts: list[int], run_one) -> list[tuple[str, list[Span], list[str]]] | None:
    """The commands of a sentence, or None when the bigger model must get the whole sentence.
    `run_one(part)` runs one command through the pipeline and gives (intent, spans, missing). None for: fewer than two parts,
    or a part that is "other". The spans of each command are moved to the chars of the whole sentence."""
    parts = cut(text, starts)
    if len(parts) < 2:
        return None
    commands = []
    for a, b in parts:
        intent, spans, missing = run_one(text[a:b])
        if intent == "other":
            return None
        commands.append((intent, [(k, x + a, y + a) for k, x, y in spans], missing))
    return commands
