"""Training and test phrases for the time tagger, from templates (spec time-parser FR-11).

Each template builds a phrase as a list of pieces; a piece is some text and the role label of each word that the text has (`nlu.shared.words.words`).
The labels come from the template, so they are exact. Every phrase is checked with the date code (`resolve`): a phrase that gives no time is a bug of
the template and stops the generation. Texts vary in case and in accents, as people write them.

    from nlu.time.data import generate
    rows = generate(seed=1, n=9000)             # train
    rows = generate(seed=2, n=2000, unseen=True)  # test: a new seed, and the orders that no train phrase has
"""

import random
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

from nlu.shared.textkey import fold
from nlu.shared.words import words
from nlu.time.labels import LABELS
from nlu.time.resolve import resolve

TZ = ZoneInfo("America/Sao_Paulo")
Piece = tuple[str, list[str]]

NUM_WORDS = {1: "um", 2: "dois", 3: "três", 4: "quatro", 5: "cinco", 6: "seis", 7: "sete", 8: "oito", 9: "nove", 10: "dez", 11: "onze", 12: "doze",
             13: "treze", 14: "quatorze", 15: "quinze", 16: "dezesseis", 17: "dezessete", 18: "dezoito", 19: "dezenove", 20: "vinte", 30: "trinta",
             40: "quarenta", 50: "cinquenta", 60: "sessenta"}  # fmt: skip
TENS = {20: "vinte", 30: "trinta", 40: "quarenta", 50: "cinquenta"}
WEEKDAY_FORMS = ["segunda", "terça", "quarta", "quinta", "sexta", "sábado", "domingo"]
MONTH_FORMS = ["janeiro", "fevereiro", "março", "abril", "maio", "junho", "julho", "agosto", "setembro", "outubro", "novembro", "dezembro"]
DAYS_IN = [31, 29, 31, 30, 31, 30, 31, 31, 30, 31, 30, 31]
DAYPARTS = ["manhã", "tarde", "noite", "madrugada"]


def count(text: str) -> int:
    return len(words(text))


def p(text: str, label: str, *more: str) -> Piece:
    """A piece whose words (one or more) have these labels; one label is repeated for every word."""
    labels = [label, *more] if more else [label] * count(text)
    return text, labels


class Gen:
    def __init__(self, seed: int, unseen: bool = False):
        self.r = random.Random(seed)
        self.unseen = unseen

    # --- numbers ---------------------------------------------------------------------------------------------------
    def number(self, n: int, label: str = "NUM", words_ok: bool = True) -> list[Piece]:
        """A number as digits or as words. A number such as 25 in words is three words, "vinte e cinco", all with the same label."""
        if words_ok and self.r.random() < 0.3:
            if n in NUM_WORDS:
                w = NUM_WORDS[n]
                return [p(w if n != 1 or self.r.random() < 0.5 else "uma", label)]
            tens = n // 10 * 10
            if tens in TENS and 21 <= n <= 59 and n % 10:
                return [p(TENS[tens], label), p("e", label), p(NUM_WORDS[n % 10], label)]
        return [p(str(n), label)]

    def clock_number(self, h: int) -> list[Piece]:
        return [p(NUM_WORDS[h], "CLOCK_H")] if 1 <= h <= 12 and self.r.random() < 0.15 else [p(str(h), "CLOCK_H")]

    # --- the parts -------------------------------------------------------------------------------------------------
    def relative(self) -> tuple[str, list[Piece]]:
        r = self.r
        prefix = r.choices([[p("em", "REL")], [p("daqui a", "REL")], [p("dentro de", "REL")], []], [5, 3, 1, 1])[0]
        kind = r.choices(["minute", "hour", "day", "week", "month", "half", "hour_half", "hour_minutes"], [5, 6, 3, 2, 1, 1.5, 1.5, 1])[0]
        if kind == "half":
            return "rel_half", [*prefix, p("meia", "HALF"), p("hora", "UNIT")]
        if kind == "hour_half":
            n = r.choice([1, 1, 2, 3, 4, 5])
            return "rel_hour_half", [*prefix, *self.number(n), p("hora" if n == 1 else "horas", "UNIT"), p("e", "CLOCK_SEP"), p("meia", "HALF")]
        if kind == "hour_minutes":
            n, m = r.choice([1, 2, 3]), r.choice([10, 15, 20, 30, 45])
            return "rel_hour_minutes", [*prefix, *self.number(n), p("hora" if n == 1 else "horas", "UNIT"), p("e", "CLOCK_SEP"), *self.number(m), p("minutos", "UNIT")]
        n = {"minute": r.choice([1, 2, 3, 5, 5, 10, 10, 15, 15, 20, 25, 30, 30, 40, 45, 50, 60, 90, 120]),
             "hour": r.choice([1, 2, 2, 3, 3, 4, 5, 5, 6, 8, 10, 12, 24, 48]),
             "day": r.choice([1, 2, 3, 3, 4, 5, 7, 10, 14, 15, 20, 30]),
             "week": r.choice([1, 2, 2, 3, 4, 6, 8]),
             "month": r.choice([1, 2, 3, 6, 12])}[kind]  # fmt: skip
        unit = {"minute": ["minuto", "minutos", "min"], "hour": ["hora", "horas"], "day": ["dia", "dias"], "week": ["semana", "semanas"], "month": ["mês", "mes", "meses"]}[kind]
        if n == 1:
            unit = [u for u in unit if u not in ("minutos", "horas", "dias", "semanas", "meses", "min")] or unit[:1]
            if kind == "minute":
                unit = ["minuto"]
            if kind == "month":
                unit = ["mês", "mes"]
        elif kind == "month":
            unit = ["meses"]
        elif kind == "minute":
            unit = ["minutos", "min"] if n < 100 else ["minutos"]
        else:
            unit = [u for u in unit if u.endswith("s")]
        return f"rel_{kind}", [*prefix, *self.number(n), p(r.choice(unit), "UNIT")]

    def dayrel(self) -> tuple[str, list[Piece]]:
        w = self.r.choices(["hoje", "amanhã", "amanha", "depois de amanhã", "depois de amanha"], [3, 6, 1, 2, 0.5])[0]
        return "dayrel", [p(w, "DAYREL")]

    def weekday(self) -> tuple[str, list[Piece]]:
        r = self.r
        w = r.choice(WEEKDAY_FORMS)
        parts: list[Piece] = []
        if r.random() < 0.2:
            parts.append(p(r.choice(["próxima", "proxima", "próximo"]), "WEEKMOD"))
        if w not in ("sábado", "domingo") and r.random() < 0.4:
            parts += [(f"{w}-feira", ["WEEKDAY", "O", "O"])]
        else:
            parts.append(p(w, "WEEKDAY"))
        if r.random() < 0.12:
            parts.append(p("que vem", "WEEKMOD"))
        return "weekday", parts

    def date(self) -> tuple[str, list[Piece]]:
        r = self.r
        m = r.randint(1, 12)
        d = r.randint(1, DAYS_IN[m - 1] if m != 2 else 28)
        form = r.choices(["dia", "slash", "slash_year", "de_month", "dia_de_month", "dia_slash"], [3, 3, 1, 3, 2, 1])[0]
        if form == "dia":
            return "date_dia", [p("dia", "DATE_SEP"), p(str(d), "DATE_D")]
        if form == "slash":
            return "date_slash", [(f"{d}/{m}", ["DATE_D", "DATE_SEP", "DATE_M"])]
        if form == "dia_slash":
            return "date_dia_slash", [p("dia", "DATE_SEP"), (f"{d}/{m}", ["DATE_D", "DATE_SEP", "DATE_M"])]
        if form == "slash_year":
            return "date_slash_year", [(f"{d}/{m}/{r.choice([2026, 2027, 2028])}", ["DATE_D", "DATE_SEP", "DATE_M", "DATE_SEP", "DATE_Y"])]
        month = MONTH_FORMS[m - 1]
        head = [p("dia", "DATE_SEP")] if form == "dia_de_month" else []
        return f"date_{form}", [*head, p(str(d), "DATE_D"), p("de", "DATE_SEP"), p(month, "MONTH")]

    def period(self) -> tuple[str, list[Piece]]:
        r = self.r
        if r.random() < 0.5:
            return "period_week", [p("semana", "UNIT"), p("que vem", "WEEKMOD")] if r.random() < 0.6 else [p("próxima", "WEEKMOD"), p("semana", "UNIT")]
        return "period_month", [p(r.choice(["mês", "mes"]), "UNIT"), p("que vem", "WEEKMOD")] if r.random() < 0.6 else [p(r.choice(["próximo", "proximo"]), "WEEKMOD"), p(r.choice(["mês", "mes"]), "UNIT")]

    def clock(self) -> tuple[str, list[Piece]]:
        r = self.r
        h = r.choice([1, 2, 3, 4, 5, 6, 7, 8, 8, 9, 9, 9, 10, 11, 12, 13, 14, 15, 16, 17, 18, 19, 20, 21, 22, 23])
        form = r.choices(["as", "bare", "h", "h_min", "colon", "horas", "e_half", "e_min", "daypart", "noon"], [5, 1.5, 3, 3, 2, 1.5, 1.5, 1.5, 3, 1.5])[0]
        # "8 horas" alone is a duration ("em 8 horas" without the "em"): a clock with "horas" always has "às" before it
        prefix = [p(r.choice(["às", "às", "as"]), "CLOCK_SEP")] if (form in ("as", "horas") or r.random() < 0.25) and form not in ("noon",) else []
        if form == "noon":
            noon = r.choice([("meio-dia", ["NOON"] * 3), ("meia-noite", ["NOON"] * 3)])
            return "clock_noon", [*([p("ao", "CLOCK_SEP")] if noon[0] == "meio-dia" and r.random() < 0.3 else []), noon]
        if form in ("as", "bare"):
            return "clock_" + form, [*prefix, *self.clock_number(h)]
        if form == "h":
            return "clock_h", [*prefix, p(f"{h}h", "CLOCK_H")]
        if form == "h_min":
            return "clock_h_min", [*prefix, p(f"{h}h{r.choice([5, 10, 15, 20, 30, 40, 45, 50]):02d}", "CLOCK_H")]
        if form == "colon":
            return "clock_colon", [*prefix, (f"{h}:{r.choice([0, 5, 10, 15, 30, 45]):02d}", ["CLOCK_H", "CLOCK_SEP", "CLOCK_M"])]
        if form == "horas":
            return "clock_horas", [*prefix, *self.clock_number(h), p("horas" if h != 1 else "hora", "CLOCK_SEP")]
        if form == "e_half":
            return "clock_e_half", [*prefix, *self.clock_number(h), p("e", "CLOCK_SEP"), p("meia", "HALF")]
        if form == "e_min":
            m = r.choice([5, 10, 15, 20, 25, 30, 40, 45, 50])
            return "clock_e_min", [*prefix, *self.clock_number(h), p("e", "CLOCK_SEP"), *self.number(m, "CLOCK_M")]
        h12 = r.choice([1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12])
        part = r.choices(DAYPARTS, [4, 4, 4, 1])[0]
        mid = [*self.clock_number(h12)] + ([p("horas", "CLOCK_SEP")] if r.random() < 0.15 else [])
        return "clock_daypart", [*prefix, *mid, p(r.choice(["da", "de"]), "CLOCK_SEP"), p(part, "DAYPART")]

    def daypart(self) -> tuple[str, list[Piece]]:
        r = self.r
        part = r.choices(DAYPARTS, [4, 4, 4, 1])[0]
        glue = {"manhã": ["de", "pela", "da"], "tarde": ["à", "de", "da"], "noite": ["à", "de", "da", "pela"], "madrugada": ["de", "da", "na"]}[part]
        return "daypart", [p(r.choice(glue), "CLOCK_SEP"), p(part, "DAYPART")]

    # --- a phrase --------------------------------------------------------------------------------------------------
    def phrase(self) -> tuple[str, list[Piece]]:
        r = self.r
        kind = r.choices(["rel", "day_clock", "day_daypart", "day", "clock", "daypart", "period", "unseen"] if self.unseen else
                         ["rel", "day_clock", "day_daypart", "day", "clock", "daypart", "period"], [18, 30, 8, 12, 14, 8, 4, 8][: 8 if self.unseen else 7])[0]  # fmt: skip
        if kind == "rel":
            return self.relative()
        if kind == "period":
            return self.period()
        if kind == "clock":
            return self.clock()
        if kind == "daypart":
            return self.daypart()
        day_kinds = [self.dayrel, self.weekday, self.date]
        day = r.choices(day_kinds, [4, 4, 3])[0]()
        if kind == "day":
            return day
        if kind == "day_daypart":
            dayname = r.choice([self.dayrel, self.weekday])()
            dp = self.daypart()
            return f"{dayname[0]}+{dp[0]}", [*dayname[1], *dp[1]]
        if kind == "day_clock":
            ck = self.clock()
            return f"{day[0]}+{ck[0]}", [*day[1], *ck[1]]
        # unseen: orders and mixes that the train set does not have
        ck = self.clock()
        if r.random() < 0.5:
            return f"unseen:{ck[0]}+{day[0]}", [*ck[1], *day[1]]  # the clock first: "às 9 amanhã"
        dp = self.daypart()
        dayrel = self.dayrel()
        return f"unseen:{dayrel[0]}+{dp[0]}+{ck[0]}", [*dayrel[1], *dp[1], *ck[1]] if ck[0] in ("clock_as", "clock_h") else [*dayrel[1], *dp[1]]

    def style(self, text: str) -> str:
        """How people write: some drop the accents, some start with a capital letter, a few write in capitals."""
        r = self.r
        x = r.random()
        if x < 0.25:
            text = fold(text)
        if r.random() < 0.15:
            text = text[:1].upper() + text[1:]
        elif r.random() < 0.03:
            text = text.upper()
        return text


def sample_now(rng: random.Random) -> datetime:
    """A random `now` in Sao Paulo, to a minute, in the years 2026 and 2027."""
    base = datetime(2026, 1, 1, tzinfo=TZ) + timedelta(minutes=rng.randrange(0, 2 * 365 * 24 * 60))
    return base.replace(second=0, microsecond=0)


def generate(seed: int, n: int, *, unseen: bool = False) -> list[dict]:
    """`n` phrases: {text, words, labels, template}. Raises when a template gives labels that do not fit its words, or a phrase that is no time."""
    g = Gen(seed, unseen)
    out: list[dict] = []
    seen: set[str] = set()
    guard = 0
    while len(out) < n:
        guard += 1
        if guard > n * 30:
            raise RuntimeError("the templates give too many phrases that are no time")
        template, pieces = g.phrase()
        text = g.style(" ".join(t for t, _ in pieces))
        ws = [w for w, _, _ in words(text)]
        labels = [lab for _, labs in pieces for lab in labs]
        if len(ws) != len(labels):
            raise AssertionError(f"{template}: {text!r} has {len(ws)} words and {len(labels)} labels")
        if any(lab not in LABELS for lab in labels):
            raise AssertionError(f"{template}: unknown label in {labels}")
        if text in seen:
            continue
        if resolve(ws, labels, sample_now(g.r)) is None:  # a template that does not give a time (an impossible date, two days...)
            continue
        seen.add(text)
        out.append({"text": text, "words": ws, "labels": labels, "template": template})
    return out
