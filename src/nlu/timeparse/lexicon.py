"""The words of time phrases, in one place: the resolver and the data generator both read them (spec time-parser 7.3).

Every key is a folded word (no accents, lower case: `nlu.textkey.fold`).
"""

NUMBERS = {
    "um": 1, "uma": 1, "dois": 2, "duas": 2, "tres": 3, "quatro": 4, "cinco": 5, "seis": 6, "sete": 7, "oito": 8, "nove": 9, "dez": 10,
    "onze": 11, "doze": 12, "treze": 13, "quatorze": 14, "catorze": 14, "quinze": 15, "dezesseis": 16, "dezessete": 17, "dezoito": 18,
    "dezenove": 19, "vinte": 20, "trinta": 30, "quarenta": 40, "cinquenta": 50, "sessenta": 60, "cem": 100,
}  # fmt: skip

# unit word -> (unit, factor): the factor is how many of the unit the word stands for ("min" is one minute)
UNITS = {
    "minuto": "minute", "minutos": "minute", "min": "minute", "hora": "hour", "horas": "hour", "h": "hour", "dia": "day", "dias": "day",
    "semana": "week", "semanas": "week", "mes": "month", "meses": "month",
}  # fmt: skip

WEEKDAYS = {"segunda": 0, "terca": 1, "quarta": 2, "quinta": 3, "sexta": 4, "sabado": 5, "domingo": 6}

MONTHS = {
    "janeiro": 1, "fevereiro": 2, "marco": 3, "abril": 4, "maio": 5, "junho": 6, "julho": 7, "agosto": 8, "setembro": 9, "outubro": 10,
    "novembro": 11, "dezembro": 12, "jan": 1, "fev": 2, "mar": 3, "abr": 4, "mai": 5, "jun": 6, "jul": 7, "ago": 8, "set": 9, "out": 10,
    "nov": 11, "dez": 12,
}  # fmt: skip

# the hour that a day part stands for when it comes alone, and how it reads a clock hour ("9 da noite" is 21:00)
DAYPARTS = {"manha": 9, "tarde": 15, "noite": 20, "madrugada": 5}

DAYREL = {"hoje": 0, "amanha": 1, "depois de amanha": 2}

NEXT_WORDS = {"que", "vem", "proxima", "proximo", "seguinte"}

LABELS = [
    "O", "REL", "NUM", "UNIT", "DAYREL", "WEEKDAY", "WEEKMOD", "DATE_D", "DATE_M", "DATE_Y", "MONTH", "DATE_SEP", "CLOCK_H", "CLOCK_M",
    "CLOCK_SEP", "HALF", "DAYPART", "NOON",
]  # fmt: skip

MAX_YEARS = 5  # a result further than this is not a time that a reminder means
MAX_NUMBER = 9999
