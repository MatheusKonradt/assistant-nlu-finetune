"""The date code: the role of each word (from the tagger) and `now` give an exact date and time (spec time-parser FR-3 to FR-9).

The model never writes a date: it labels words (`lexicon.LABELS`). Here the values are read from the words with the lexicon, and the rules of the
spec build the result. The function is pure: the same words, labels, `now` and time zone always give the same result (NFR-2).
"""

import calendar
import re
from dataclasses import dataclass, field
from datetime import date, datetime, time, timedelta, timezone
from zoneinfo import ZoneInfo

from nlu.shared.textkey import fold
from nlu.time.lexicon import DAYPARTS, DAYREL, MAX_NUMBER, MAX_YEARS, MONTHS, NUMBERS, UNITS, WEEKDAYS

DEFAULT_HOUR = 9  # a day with no hour (FR-6)
RUNS = {"NUM", "DAYREL", "NOON", "CLOCK_M"}  # labels whose consecutive words are one value ("vinte e cinco", "depois de amanha", "meio-dia")
_CLOCK = re.compile(r"^(\d{1,2})h(\d{2})?$")


@dataclass
class Parsed:
    due_at: datetime  # aware, UTC
    local: datetime  # aware, in the time zone of the user
    date_only: bool = False  # the phrase had no hour
    defaulted: tuple[str, ...] = ()  # what the code chose for the user: "hour" (no hour), "daypart" (the hour of a day part), "week_start"


class _Bad(Exception):
    """The words do not make a time."""


@dataclass
class _Parts:
    rel: list[tuple[float, str]] = field(default_factory=list)  # (amount, unit) of a relative phrase
    rel_word: bool = False
    pending: float | None = None  # a number that waits for its unit
    last_unit: str | None = None
    dayrel: int | None = None
    weekday: int | None = None
    next_word: bool = False
    period: str | None = None  # "week" or "month": "semana que vem"
    day: int | None = None
    month: int | None = None
    year: int | None = None
    hour: int | None = None
    minute: int | None = None
    daypart: str | None = None
    noon: str | None = None  # "noon" or "midnight"


def _number(words: list[str]) -> int | None:
    """A whole number from digits or from number words ("vinte e cinco" is 25). None when a word is not a number."""
    total, seen = 0, False
    for w in words:
        f = fold(w)
        if f == "e":
            continue
        if f.isdigit():
            total += int(f)
        elif f in NUMBERS:
            total += NUMBERS[f]
        else:
            return None
        seen = True
    return total if seen else None


def _once(current, value):
    """A role that the phrase says twice is not a time ("amanha sexta", two clock hours)."""
    if current is not None:
        raise _Bad
    return value


def _collect(ws: list[str], labels: list[str]) -> _Parts:
    p = _Parts()
    i, n = 0, len(ws)
    while i < n:
        label, j = labels[i], i
        while label in RUNS and j + 1 < n and labels[j + 1] == label:
            j += 1
        run = ws[i : j + 1]
        w = fold(ws[i])
        if label == "REL":
            p.rel_word = True
        elif label == "NUM":
            v = _number(run)
            if v is None or v < 0 or v > MAX_NUMBER:
                raise _Bad
            p.pending = float(v)
        elif label == "HALF":
            nxt = labels[i + 1] if i + 1 < n else ""
            if p.pending is None and nxt == "UNIT":
                p.pending = 0.5  # "meia hora"
            elif p.last_unit is not None and (p.rel_word or p.rel):
                p.rel.append((0.5, p.last_unit))  # "uma hora e meia"
            elif p.hour is not None and p.minute is None:
                p.minute = 30  # "9 e meia"
            else:
                raise _Bad
        elif label == "UNIT":
            unit = UNITS.get(w)
            if unit is None:
                raise _Bad
            if p.pending is not None:
                p.rel.append((p.pending, unit))
                p.last_unit, p.pending = unit, None
            elif unit in ("week", "month") and p.period is None:
                p.period = unit  # "semana que vem"
            else:
                raise _Bad
        elif label == "DAYREL":
            key = " ".join(fold(x) for x in run)
            if key not in DAYREL:
                raise _Bad
            p.dayrel = _once(p.dayrel, DAYREL[key])
        elif label == "WEEKDAY":
            if w not in WEEKDAYS:
                raise _Bad
            p.weekday = _once(p.weekday, WEEKDAYS[w])
        elif label == "WEEKMOD":
            p.next_word = True
        elif label == "DATE_D":
            v = _number([w])
            if v is None or not 1 <= v <= 31:
                raise _Bad
            p.day = _once(p.day, v)
        elif label == "DATE_M":
            v = _number([w])
            if v is None or not 1 <= v <= 12:
                raise _Bad
            p.month = _once(p.month, v)
        elif label == "MONTH":
            if w not in MONTHS:
                raise _Bad
            p.month = _once(p.month, MONTHS[w])
        elif label == "DATE_Y":
            v = _number([w])
            if v is None or not 1900 <= v <= 2200:
                raise _Bad
            p.year = _once(p.year, v)
        elif label == "CLOCK_H":
            m = _CLOCK.match(w)
            if m:
                p.hour = _once(p.hour, int(m.group(1)))
                if m.group(2):
                    p.minute = _once(p.minute, int(m.group(2)))
            else:
                v = _number([w])
                if v is None:
                    raise _Bad
                p.hour = _once(p.hour, v)
        elif label == "CLOCK_M":
            v = _number(run)  # "quarenta e cinco" is one run
            if v is None or not 0 <= v <= 59:
                raise _Bad
            p.minute = _once(p.minute, v)
        elif label == "DAYPART":
            if w not in DAYPARTS:
                raise _Bad
            p.daypart = _once(p.daypart, w)
        elif label == "NOON":
            key = " ".join(fold(x) for x in run if x.isalnum())
            if key not in ("meio dia", "meia noite"):
                raise _Bad
            p.noon = _once(p.noon, "noon" if key == "meio dia" else "midnight")
        i = j + 1
    if p.pending is not None:
        raise _Bad  # a number with no unit
    return p


def _add_months(d: date, months: int) -> date:
    y, m = divmod(d.month - 1 + months, 12)
    year, month = d.year + y, m + 1
    return d.replace(year=year, month=month, day=min(d.day, calendar.monthrange(year, month)[1]))


def _relative(p: _Parts, now: datetime) -> datetime:
    base = now.replace(second=0, microsecond=0)
    minutes, days, months = 0.0, 0.0, 0
    for amount, unit in p.rel:
        if unit == "minute":
            minutes += amount
        elif unit == "hour":
            minutes += amount * 60
        elif unit == "day":
            days += amount
        elif unit == "week":
            days += amount * 7
        else:
            months += int(amount)
            days += (amount - int(amount)) * 30
    if minutes == 0 and days == 0 and months == 0:
        raise _Bad  # "em 0 minutos"
    out = base
    if months:
        d2 = _add_months(out.date(), months)
        out = out.replace(year=d2.year, month=d2.month, day=d2.day)
    return out + timedelta(days=days, minutes=minutes)


def _clock(p: _Parts) -> tuple[int, int, bool, list[str]]:
    """(hour, minute, ambiguous, defaulted) of the clock words. `ambiguous`: an hour from 1 to 11 with no day part, which can be AM or PM."""
    if p.noon is not None:
        if p.hour is not None or p.daypart is not None:
            raise _Bad
        return (12 if p.noon == "noon" else 0), 0, False, []
    if p.hour is None:
        if p.minute is not None:
            raise _Bad
        if p.daypart is not None:
            return DAYPARTS[p.daypart], 0, False, ["daypart"]
        return DEFAULT_HOUR, 0, False, ["hour"]
    h, mi = p.hour, p.minute or 0
    if h > 23 or mi > 59:
        raise _Bad
    if p.daypart is None:
        return h, mi, 1 <= h <= 11, []
    if h > 12:
        return h, mi, False, []
    if p.daypart in ("tarde", "noite"):
        h = h + 12 if h < 12 else (0 if (h == 12 and p.daypart == "noite") else h)
    elif h == 12 and p.daypart == "madrugada":
        h = 0
    return h, mi, False, []


def _next_date(p: _Parts, today: date) -> date:
    """The day of a date phrase: "dia 5", "15/12", "10 de novembro", "15/12/2026"."""
    d = p.day
    if d is None:
        raise _Bad
    if p.year is not None:
        return date(p.year, p.month or today.month, d)
    if p.month is None:  # "dia 5": this month if it is not past, else the next month that has the day
        y, m = today.year, today.month
        for _ in range(14):
            if d <= calendar.monthrange(y, m)[1] and date(y, m, d) >= today:
                return date(y, m, d)
            y, m = (y + 1, 1) if m == 12 else (y, m + 1)
        raise _Bad
    for y in range(today.year, today.year + 9):  # a date with no year: the next time that it happens (a 29 of February may be some years away)
        if d <= calendar.monthrange(y, p.month)[1] and date(y, p.month, d) >= today:
            return date(y, p.month, d)
    raise _Bad


def _localize(d: date, h: int, mi: int, tz: ZoneInfo) -> datetime:
    """A wall time in the zone. A time that does not exist (the jump of a summer time) moves to the first valid time after the jump."""
    return datetime.combine(d, time(h, mi), tzinfo=tz).astimezone(timezone.utc).astimezone(tz)


def _join_number_words(ws: list[str], labels: list[str]) -> list[str]:
    """The "e" inside a number in words ("quarenta e cinco") belongs to the number: it takes the label of the numbers around it, whatever the model said."""
    out = list(labels)
    for i in range(1, len(ws) - 1):
        if fold(ws[i]) == "e" and labels[i - 1] == labels[i + 1] and labels[i - 1] in ("NUM", "CLOCK_M"):
            out[i] = labels[i - 1]
    return out


def resolve(ws: list[str], labels: list[str], now: datetime) -> Parsed | None:
    """The time of a phrase. `ws` are its words, `labels` the role of each one, `now` an aware datetime. None when the words are not a time."""
    if len(ws) != len(labels) or not ws:
        return None
    labels = _join_number_words(ws, labels)
    try:
        return _resolve(_collect(ws, labels), now)
    except (_Bad, ValueError, OverflowError):
        return None


def _resolve(p: _Parts, now: datetime) -> Parsed | None:
    tz = now.tzinfo if isinstance(now.tzinfo, ZoneInfo) else ZoneInfo("America/Sao_Paulo")
    now = now.astimezone(tz)
    has_day = any(x is not None for x in (p.dayrel, p.weekday, p.day, p.month, p.year, p.period))
    has_clock = any(x is not None for x in (p.hour, p.minute, p.daypart, p.noon))
    if p.rel:
        if has_day or has_clock or p.next_word:
            raise _Bad
        local = _relative(p, now)
        return _finish(local, now, False, ())
    if not (has_day or has_clock):
        return None
    if sum(x is not None for x in (p.dayrel, p.weekday)) + (1 if (p.day is not None or p.month is not None) else 0) + (1 if p.period else 0) > 1:
        raise _Bad
    hour, minute, ambiguous, defaulted = _clock(p)
    today = now.date()
    defaulted = list(defaulted)
    if p.dayrel is not None:
        day = today + timedelta(days=p.dayrel)
    elif p.weekday is not None:
        day = today + timedelta(days=(p.weekday - today.weekday()) % 7 or 7)  # strictly after today
    elif p.day is not None or p.month is not None or p.year is not None:
        day = _next_date(p, today)
    elif p.period == "week":
        day = today + timedelta(days=(0 - today.weekday()) % 7 or 7)  # the next Monday
        defaulted.append("week_start")
    elif p.period == "month":
        day = _add_months(today.replace(day=1), 1)
        defaulted.append("week_start")
    else:
        day = None
    if day is not None:  # a day is given: the hour is as written (an hour that has passed today is the caller's to refuse, FR-8)
        return _finish(_localize(day, hour, minute, tz), now, "hour" in defaulted, tuple(defaulted))
    # no day: the next time that the clock reads that time, after now
    options = sorted({hour, (hour + 12) % 24}) if ambiguous else [hour]
    for offset in range(0, 3):
        for h in options:
            local = _localize(today + timedelta(days=offset), h, minute, tz)
            if local > now:
                return _finish(local, now, "hour" in defaulted, tuple(defaulted))
    return None


def _finish(local: datetime, now: datetime, date_only: bool, defaulted: tuple[str, ...]) -> Parsed | None:
    if local > now + timedelta(days=366 * MAX_YEARS):
        return None
    return Parsed(local.astimezone(timezone.utc), local, date_only, defaulted)
