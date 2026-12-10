"""Tests that need the exported model files (nlu/out/onnx): parity with the golden fixture, OpenVINO, speed and memory (S5, S7, S29).

The speed bound (a median of at most 50 ms) depends on the load of the machine: these tests are not run in CI (`make test-model` runs them locally)."""

import json
import pathlib
import statistics
import time

import pytest

from nlu.joint.pipeline import classify, describe
from nlu.joint.runtime import Runtime
from nlu.shared.tokenizer import encode_words
from nlu.shared.words import words
from tests.conftest import MODEL_DIR

pytestmark = pytest.mark.model
GOLDEN = json.loads((pathlib.Path(__file__).parent / "fixtures" / "golden.json").read_text(encoding="utf-8"))["sentences"]
# The fixture was made by the Python bench before the service existed (the same onnxruntime, 8-bit file). Near ties may differ by version.
NEAR_TIES: set[str] = set()


def view(r, text):
    return {
        "intent": r.intent,
        "missing": r.missing,
        "slots": [[k, text[a:b]] for k, a, b in r.spans],
        "commands": [{"intent": i, "slots": [[k, text[a:b]] for k, a, b in s], "missing": m} for i, s, m in (r.commands or [])],
    }


def test_S5_the_word_pieces_equal_the_fixture():  # nlu-service S5 (FR-7)
    for g in GOLDEN:
        if g["words_len"] > 64:
            continue
        enc = encode_words([w for w, _, _ in words(g["text"])])
        assert (enc.ids, enc.word_map) == (g["word_ids"], g["word_map"]), g["text"]


def test_S5_classify_equals_the_golden_fixture(cpu_runtime):  # nlu-service S5 (FR-6, FR-7)
    different = []
    for g in GOLDEN:
        if g["words_len"] > 64:
            continue
        r = classify(g["text"], cpu_runtime)
        want = {k: g["result"][k] for k in ("intent", "missing", "slots", "commands")}
        if view(r, g["text"]) != want or abs((r.confidence or 0) - g["result"]["confidence"]) > 0.01:
            different.append(g["text"])
    assert [t for t in different if t not in NEAR_TIES] == []


def test_S5_texts_cut_at_64_pieces_are_other_and_truncated(cpu_runtime):  # nlu-service S5/S17 (FR-7, FR-11)
    long = [g for g in GOLDEN if g["words_len"] > 64]
    assert long
    for g in long:
        r = classify(g["text"], cpu_runtime)
        assert (r.intent, r.truncated, r.commands, r.runs) == ("other", True, None, 0)


def test_S7_the_offsets_with_an_emoji_are_utf16_units(cpu_runtime):  # nlu-service S7 (FR-7)
    text = "👍 adiciona pão na lista de compras"
    out = describe(text, classify(text, cpu_runtime))
    assert [s["text"] for s in out["slots"]] == ["pão", "compras"]
    units = text.encode("utf-16-le")
    for s in out["slots"]:
        assert units[2 * s["start"] : 2 * s["end"]].decode("utf-16-le") == s["text"]


def test_S17_cases_of_the_service_with_the_real_model(cpu_runtime):  # nlu-service S15 to S17 (FR-11)
    one = classify("adiciona leite na lista de compras", cpu_runtime)
    assert one.intent == "add_items" and [k for k, _, _ in one.spans] == ["ITEM", "LIST"] and one.confidence >= 0.5
    chat = classify("oi tudo bem", cpu_runtime)
    assert chat.intent == "other" and chat.commands is None
    two = classify("adiciona leite na lista de compras e depois me mostra o que tem na lista de compras", cpu_runtime)
    assert two.intent == "other" and two.commands and len(two.commands) == 2


def test_openvino_runs_the_same_path_on_its_cpu_device(tmp_path):  # nlu-service S8 (FR-8): no Intel GPU on the dev PC
    node = tmp_path / "node"
    node.write_text("")
    rt = Runtime(str(MODEL_DIR), "gpu", 4, gpu_node=str(node), openvino_device="CPU")
    cpu = Runtime(str(MODEL_DIR), "cpu", 4)
    same = 0
    real = [g for g in GOLDEN if g["set"] == "real"]
    for g in real:
        a, b = classify(g["text"], rt), classify(g["text"], cpu)
        assert a.device == "gpu" and b.device == "cpu"
        same += a.intent == b.intent
        assert a.confidence is None or abs(a.confidence - b.confidence) < 0.2
    assert same / len(real) >= 0.95


def test_S29_speed_and_memory(cpu_runtime):  # nlu-service S29 (NFR-1, NFR-2)
    real = [g["text"] for g in GOLDEN if g["set"] == "real"]
    classify(real[0], cpu_runtime)
    times = []
    for t in real:
        t0 = time.perf_counter()
        classify(t, cpu_runtime)
        times.append((time.perf_counter() - t0) * 1000)
    assert statistics.median(times) <= 50, statistics.median(times)
    with open("/proc/self/status") as f:
        rss = next(int(line.split()[1]) for line in f if line.startswith("VmRSS:")) / 1024
    assert rss <= 1536, rss


def test_S29_the_bench_runs_the_production_code_and_prints_its_numbers():  # nlu-service S29 (FR-18)
    import os
    import re
    import subprocess
    import sys

    r = subprocess.run([sys.executable, "-m", "nlu.joint.bench"], capture_output=True, text=True, env={**os.environ, "NLU_MODEL_DIR": str(MODEL_DIR)}, timeout=300)
    assert r.returncode == 0, r.stderr[-800:]
    out = r.stdout
    assert re.search(r"== cpu: load [\d.]+ s, RAM added -?\d+ MB", out)
    for needle in ("one command, unseen (401)", "one command, hand-written (112)", "split, unseen (400)", "several commands, joined (60)", "intent and slots all right", "4 threads, one command: median ms"):
        assert needle in out, needle
    median = float(re.search(r"4 threads, one command: median ms ([\d.]+)", out).group(1))
    assert median <= 50, median
    assert float(re.search(r"RAM of the process after the run: (\d+) MB", out).group(1)) <= 1536
