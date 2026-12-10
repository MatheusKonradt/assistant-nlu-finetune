"""`parse` with a fake tagger, and the runtime with no file (spec time-parser S13, S14, S15, NFR-1). No model needed."""

import logging
from datetime import datetime
from zoneinfo import ZoneInfo

import pytest

from nlu.shared.errors import ModelUnavailable
from nlu.time import TimeRuntime, parse

SP = ZoneInfo("America/Sao_Paulo")
NOW = datetime(2026, 11, 25, 16, 0, tzinfo=SP)


class FakeTagger:
    """Gives the labels that a test names for a phrase, by its words."""

    def __init__(self, labels):
        self.labels, self.seen = labels, []

    def tag(self, ws):
        self.seen.append(ws)
        return self.labels[: len(ws)]


def test_S15_the_model_gives_roles_and_the_code_gives_the_time():  # S15 (FR-10)
    t = FakeTagger(["REL", "REL", "NUM", "UNIT"])
    r = parse("daqui a 20 minutos", NOW, runtime=t)
    assert t.seen == [["daqui", "a", "20", "minutos"]] and r.local.strftime("%H:%M") == "16:20"


def test_S13_a_missing_model_file_raises_model_unavailable(tmp_path):  # S13 (FR-2, FR-13)
    with pytest.raises(ModelUnavailable):
        parse("amanhã", NOW, runtime=TimeRuntime(str(tmp_path)))
    (tmp_path / "time.int8.onnx").write_bytes(b"")
    with pytest.raises(ModelUnavailable):
        parse("amanhã", NOW, runtime=TimeRuntime(str(tmp_path)))
    (tmp_path / "time.int8.onnx").write_bytes(b"not a model")  # a half-copied or wrong file
    with pytest.raises(ModelUnavailable) as e:
        parse("amanhã", NOW, runtime=TimeRuntime(str(tmp_path)))
    assert "not a model" not in str(e.value)


def test_section_8_empty_and_long_text_have_no_result_and_do_not_run_the_model():  # section 8
    t = FakeTagger(["O"] * 50)
    assert parse("", NOW, runtime=t) is None and parse("   ", NOW, runtime=t) is None
    assert parse("amanhã " + "x" * 100, NOW, runtime=t) is None and parse("a " * 30, NOW, runtime=t) is None
    assert t.seen == []


def test_S14_text_with_no_time_part_has_no_result():  # S14 (FR-9)
    assert parse("quando der", NOW, runtime=FakeTagger(["O", "O"])) is None


def test_the_time_zone_is_a_parameter():  # FR-1
    t = FakeTagger(["DAYREL", "CLOCK_SEP", "CLOCK_H"])
    r = parse("amanhã às 9", NOW, tz="America/New_York", runtime=t)
    assert r.local.tzinfo == ZoneInfo("America/New_York") and r.local.hour == 9


def test_NFR1_the_phrase_is_never_logged(caplog, tmp_path):  # NFR-1
    caplog.set_level(logging.DEBUG)
    parse("amanhã às 9 segredo", NOW, runtime=FakeTagger(["DAYREL", "CLOCK_SEP", "CLOCK_H", "O"]))
    with pytest.raises(ModelUnavailable):
        parse("amanhã às 9 segredo", NOW, runtime=TimeRuntime(str(tmp_path)))
    assert "segredo" not in caplog.text and "amanhã" not in caplog.text
