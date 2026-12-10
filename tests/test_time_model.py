"""The tagger of the time parser with its real file (spec time-parser S15 to S18, FR-12). Needs nlu/out/onnx/time.int8.onnx: `make train-time export-time`."""

import os
import shutil
import time as clock
from datetime import datetime

import pytest

from nlu.time_bench import FIXTURE, evaluate_generated, evaluate_handwritten, latency
from nlu.timeparse import TimeRuntime, parse
from nlu.timeparse.resolve import resolve
from nlu.words import words
from tests.conftest import MODEL_DIR

pytestmark = [
    pytest.mark.model,
    pytest.mark.skipif(not (MODEL_DIR / "time.int8.onnx").exists(), reason=f"no time.int8.onnx in {MODEL_DIR} (make train-time export-time)"),
]


@pytest.fixture(scope="module")
def rt():
    return TimeRuntime(str(MODEL_DIR), 4)


def test_S15_the_roles_of_a_phrase(rt):  # S15 (FR-10)
    assert rt.tag(["daqui", "a", "20", "minutos"]) == ["REL", "REL", "NUM", "UNIT"]
    assert rt.tag(["amanhã", "às", "9"]) == ["DAYREL", "CLOCK_SEP", "CLOCK_H"]
    assert rt.tag(["sexta", "às", "15h30"]) == ["WEEKDAY", "CLOCK_SEP", "CLOCK_H"]
    assert rt.tag(["dia", "5", "de", "março"]) == ["DATE_SEP", "DATE_D", "DATE_SEP", "MONTH"]


def test_FR12_generated_phrases_of_a_new_seed_are_98_percent_exact(rt):  # FR-12, S16
    r = evaluate_generated(rt)
    assert r["exact"] / r["rows"] >= 0.98, r["wrong"][:5]


def test_S16_handwritten_phrases_are_90_percent_exact(rt):  # S16 (FR-11, FR-12)
    r = evaluate_handwritten(rt)
    assert r["rows"] >= 150 and r["exact"] / r["rows"] >= 0.90, r["wrong"][:10]


def test_S17_the_p95_latency_on_the_cpu_is_50_ms_or_less(rt):  # S17 (FR-12)
    assert latency(rt, 200)["p95"] <= 50


def test_the_whole_parse_on_the_example_of_the_spec(rt):  # S4, S6 (FR-1)
    from zoneinfo import ZoneInfo

    now = datetime(2026, 11, 25, 16, 0, tzinfo=ZoneInfo("America/Sao_Paulo"))
    assert parse("amanhã às 9", now, runtime=rt).local.strftime("%Y-%m-%d %H:%M") == "2026-11-26 09:00"
    assert parse("sexta às 15h30", now, runtime=rt).local.strftime("%Y-%m-%d %H:%M") == "2026-11-27 15:30"
    assert parse("quando der", now, runtime=rt) is None


def test_S18_a_new_file_is_loaded_within_30_s(tmp_path):  # S18 (FR-13)
    src = MODEL_DIR / "time.int8.onnx"
    shutil.copy(src, tmp_path / "time.int8.onnx")
    now = [0.0]
    rt = TimeRuntime(str(tmp_path), 2, clock=lambda: now[0])
    assert rt.tag(["amanhã"]) == ["DAYREL"]
    first = rt._sess  # noqa: SLF001
    now[0] = 10.0
    assert rt._session() is first  # inside 30 s the file is not looked at
    shutil.copy(src, tmp_path / "next.onnx")
    os.replace(tmp_path / "next.onnx", tmp_path / "time.int8.onnx")  # a new file: another inode and time
    os.utime(tmp_path / "time.int8.onnx", (clock.time() + 5, clock.time() + 5))
    now[0] = 35.0
    assert rt.tag(["amanhã"]) == ["DAYREL"] and rt._sess is not first  # noqa: SLF001


def test_the_fixture_phrases_have_words(rt):  # FR-11
    assert all(words(p["text"]) for p in __import__("json").loads(FIXTURE.read_text(encoding="utf-8"))["phrases"])
    assert resolve(["amanhã"], rt.tag(["amanhã"]), datetime(2026, 11, 25, 16, tzinfo=__import__("zoneinfo").ZoneInfo("America/Sao_Paulo"))) is not None
