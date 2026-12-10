"""The date code of the time parser, from hand-made tags and a fixed `now` (spec time-parser S1 to S12, S14, S19, section 8)."""

from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from nlu.timeparse.resolve import resolve

SP = ZoneInfo("America/Sao_Paulo")
NOW = datetime(2026, 11, 25, 16, 0, tzinfo=SP)  # Wednesday


def go(spec: str, now=NOW):
    """`spec` is "word/LABEL word/LABEL ...": the words and their roles."""
    pairs = [t.rsplit("/", 1) for t in spec.split()]
    return resolve([w for w, _ in pairs], [lab for _, lab in pairs], now)


def at(spec: str, now=NOW) -> str | None:
    r = go(spec, now)
    return None if r is None else r.local.strftime("%Y-%m-%d %H:%M")


def test_S1_hours_ahead():  # S1 (FR-3)
    r = go("em/REL 5/NUM horas/UNIT")
    assert r.local.strftime("%Y-%m-%d %H:%M") == "2026-11-25 21:00" and r.defaulted == () and r.date_only is False
    assert r.due_at.strftime("%H:%M") == "00:00" and r.due_at.utcoffset().total_seconds() == 0  # UTC


def test_S2_half_an_hour():  # S2 (FR-3)
    assert at("daqui/REL a/REL meia/HALF hora/UNIT") == "2026-11-25 16:30"


def test_S3_number_in_words_and_e_meia():  # S3 (FR-3)
    assert at("daqui/REL a/REL uma/NUM hora/UNIT e/CLOCK_SEP meia/HALF") == "2026-11-25 17:30"
    assert at("em/REL 2/NUM horas/UNIT e/CLOCK_SEP meia/HALF") == "2026-11-25 18:30"
    assert at("em/REL vinte/NUM e/NUM cinco/NUM minutos/UNIT") == "2026-11-25 16:25"
    assert at("dentro/REL de/REL 2/NUM dias/UNIT") == "2026-11-27 16:00"
    assert at("em/REL 1/NUM semana/UNIT") == "2026-12-02 16:00"
    assert at("em/REL 2/NUM meses/UNIT") == "2027-01-25 16:00"
    assert at("em/REL 10/NUM min/UNIT") == "2026-11-25 16:10"


def test_S4_tomorrow_with_an_hour():  # S4 (FR-4, FR-5)
    assert at("amanhã/DAYREL às/CLOCK_SEP 9/CLOCK_H") == "2026-11-26 09:00"
    assert at("depois/DAYREL de/DAYREL amanhã/DAYREL às/CLOCK_SEP 9h30/CLOCK_H") == "2026-11-27 09:30"
    assert at("amanha/DAYREL as/CLOCK_SEP 9/CLOCK_H :/CLOCK_SEP 30/CLOCK_M") == "2026-11-26 09:30"


def test_S5_tomorrow_with_no_hour():  # S5 (FR-4, FR-6)
    r = go("amanhã/DAYREL")
    assert r.local.strftime("%Y-%m-%d %H:%M") == "2026-11-26 09:00" and r.date_only is True and r.defaulted == ("hour",)


def test_S6_weekday():  # S6 (FR-4, FR-7)
    assert at("sexta/WEEKDAY às/CLOCK_SEP 15h30/CLOCK_H") == "2026-11-27 15:30"
    assert at("quarta/WEEKDAY às/CLOCK_SEP 10h/CLOCK_H") == "2026-12-02 10:00"  # today is Wednesday: the next one, strictly after today
    assert at("segunda/WEEKDAY -/O feira/O que/WEEKMOD vem/WEEKMOD") == "2026-11-30 09:00"
    assert at("próxima/WEEKMOD terça/WEEKDAY às/CLOCK_SEP 8/CLOCK_H") == "2026-12-01 08:00"
    assert at("sabado/WEEKDAY") == "2026-11-28 09:00"


def test_S7_date():  # S7 (FR-4, FR-7)
    assert at("dia/DATE_SEP 5/DATE_D") == "2026-12-05 09:00"
    assert at("15/DATE_D //DATE_SEP 12/DATE_M") == "2026-12-15 09:00"
    assert at("10/DATE_D de/DATE_SEP novembro/MONTH") == "2027-11-10 09:00"  # this year it is past
    assert at("25/DATE_D de/DATE_SEP novembro/MONTH às/CLOCK_SEP 18/CLOCK_H") == "2026-11-25 18:00"  # today is allowed
    assert at("15/DATE_D //DATE_SEP 12/DATE_M //DATE_SEP 2026/DATE_Y") == "2026-12-15 09:00"
    assert at("dia/DATE_SEP 31/DATE_D") == "2026-12-31 09:00"


def test_S8_clock_words():  # S8 (FR-5, FR-6)
    assert at("hoje/DAYREL às/CLOCK_SEP 3/CLOCK_H da/CLOCK_SEP tarde/DAYPART") == "2026-11-25 15:00"  # past: the caller decides (FR-8)
    assert at("meio/NOON -/NOON dia/NOON") == "2026-11-26 12:00"
    assert at("meia/NOON -/NOON noite/NOON") == "2026-11-26 00:00"
    assert at("9/CLOCK_H e/CLOCK_SEP meia/HALF", now=datetime(2026, 11, 25, 7, 0, tzinfo=SP)) == "2026-11-25 09:30"
    assert at("amanhã/DAYREL 9/CLOCK_H e/CLOCK_SEP quinze/CLOCK_M") == "2026-11-26 09:15"
    assert at("amanhã/DAYREL 15/CLOCK_H horas/CLOCK_SEP") == "2026-11-26 15:00"
    assert at("amanhã/DAYREL 9/CLOCK_H da/CLOCK_SEP noite/DAYPART") == "2026-11-26 21:00"
    assert at("amanhã/DAYREL 9/CLOCK_H da/CLOCK_SEP manhã/DAYPART") == "2026-11-26 09:00"
    assert at("amanhã/DAYREL 12/CLOCK_H da/CLOCK_SEP noite/DAYPART") == "2026-11-26 00:00"


def test_S9_day_part():  # S9 (FR-5, FR-6)
    r = go("amanhã/DAYREL à/CLOCK_SEP noite/DAYPART")
    assert r.local.strftime("%Y-%m-%d %H:%M") == "2026-11-26 20:00" and r.defaulted == ("daypart",)
    assert at("de/CLOCK_SEP manhã/DAYPART") == "2026-11-26 09:00"  # 09:00 today has passed
    assert at("à/CLOCK_SEP noite/DAYPART") == "2026-11-25 20:00"
    assert at("sexta/WEEKDAY à/CLOCK_SEP tarde/DAYPART") == "2026-11-27 15:00"
    assert at("de/CLOCK_SEP madrugada/DAYPART") == "2026-11-26 05:00"


def test_S10_an_hour_with_no_day_part():  # S10 (FR-6)
    assert at("às/CLOCK_SEP 5/CLOCK_H") == "2026-11-25 17:00"  # the next 5 o'clock after 16:00
    assert at("às/CLOCK_SEP 9/CLOCK_H") == "2026-11-25 21:00"  # the next 9 o'clock is tonight (spec decision)
    assert at("às/CLOCK_SEP 3/CLOCK_H") == "2026-11-26 03:00"
    assert at("às/CLOCK_SEP 17/CLOCK_H") == "2026-11-25 17:00" and at("às/CLOCK_SEP 15/CLOCK_H") == "2026-11-26 15:00"
    assert at("às/CLOCK_SEP 12/CLOCK_H") == "2026-11-26 12:00"


def test_S11_impossible_date():  # S11 (FR-7)
    assert go("31/DATE_D //DATE_SEP 2/DATE_M") is None
    assert go("30/DATE_D de/DATE_SEP fevereiro/MONTH") is None


def test_S12_past_hour_today():  # S12 (FR-8)
    assert at("hoje/DAYREL às/CLOCK_SEP 9/CLOCK_H") == "2026-11-25 09:00"


def test_S14_no_time_in_the_words():  # S14 (FR-9)
    assert go("quando/O der/O") is None
    assert go("amanhã/DAYREL sexta/WEEKDAY") is None  # two days
    assert go("às/CLOCK_SEP 9/CLOCK_H às/CLOCK_SEP 10/CLOCK_H") is None  # two hours
    assert go("em/REL 5/NUM horas/UNIT amanhã/DAYREL") is None  # relative and a day
    assert go("em/REL 5/NUM") is None  # a number with no unit


def test_the_e_inside_a_number_in_words_belongs_to_the_number():  # robustness: the model may label that "e" as a clock word
    assert at("amanhã/DAYREL 10/CLOCK_H e/CLOCK_SEP quarenta/CLOCK_M e/CLOCK_SEP cinco/CLOCK_M") == "2026-11-26 10:45"
    assert at("em/REL vinte/NUM e/CLOCK_SEP cinco/NUM minutos/UNIT") == "2026-11-25 16:25"
    assert at("em/REL 2/NUM horas/UNIT e/CLOCK_SEP meia/HALF") == "2026-11-25 18:30"  # this "e" is not between numbers: untouched


def test_the_week_and_the_month_that_come():  # FR-6
    r = go("semana/UNIT que/WEEKMOD vem/WEEKMOD")
    assert r.local.strftime("%Y-%m-%d %H:%M") == "2026-11-30 09:00" and "week_start" in r.defaulted
    assert at("mês/UNIT que/WEEKMOD vem/WEEKMOD") == "2026-12-01 09:00"


@pytest.mark.parametrize(
    "spec",
    [
        "às/CLOCK_SEP 24/CLOCK_H", "às/CLOCK_SEP 25/CLOCK_H", "9/CLOCK_H :/CLOCK_SEP 60/CLOCK_M", "em/REL 0/NUM minutos/UNIT", "em/REL 10000/NUM dias/UNIT",
        "em/REL 99/NUM meses/UNIT", "", "xyz/CLOCK_H", "amanhã/DAYPART",
    ],
)  # fmt: skip
def test_section_8_inputs_with_no_result(spec):  # section 8
    assert go(spec) is None


def test_accents_and_case_do_not_matter():  # section 8
    assert at("SÁBADO/WEEKDAY") == at("sabado/WEEKDAY") == "2026-11-28 09:00"
    assert at("AMANHÃ/DAYREL") == at("amanha/DAYREL")
    assert at("5/DATE_D de/DATE_SEP MARÇO/MONTH") == "2027-03-05 09:00"


def test_mixed_digits_and_words():  # section 8
    assert at("em/REL 2/NUM horas/UNIT e/CLOCK_SEP meia/HALF") == "2026-11-25 18:30"


def test_the_result_is_always_after_now_for_a_relative_phrase_and_within_five_years():  # FR-8
    assert go("dia/DATE_SEP 15/DATE_D //DATE_SEP 1/DATE_M //DATE_SEP 2035/DATE_Y") is None  # more than 5 years ahead


def test_S19_a_time_that_does_not_exist_moves_after_the_jump():  # S19 (NFR-3)
    now = datetime(2018, 11, 3, 16, 0, tzinfo=SP)  # Brazil had a summer time until 2019: 2018-11-04 00:00 did not exist
    r = go("amanhã/DAYREL meia/NOON -/NOON noite/NOON", now)
    assert r.local.strftime("%Y-%m-%d %H:%M") == "2018-11-04 01:00"
    assert go("amanhã/DAYREL meia/NOON -/NOON noite/NOON", now).due_at.tzinfo is not None


def test_the_function_is_pure():  # NFR-2
    spec = "amanhã/DAYREL às/CLOCK_SEP 9/CLOCK_H"
    assert go(spec) == go(spec)
