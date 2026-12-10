"""The pipeline without a model: describe, status, the cases that never run the model, the text key (nlu-service S7, S9, S17)."""

import numpy as np
import pytest

from nlu.joint.pipeline import Result, classify, describe, status_of
from nlu.joint.runtime import RunOut
from nlu.shared.errors import ModelUnavailable
from nlu.shared.textkey import text_key


class FakeRuntime:
    """Gives fixed scores for every input and counts the runs."""

    def __init__(self, intent=0, boom=None):
        self.intent, self.boom, self.runs = intent, boom, 0

    def run(self, ids):
        self.runs += 1
        if self.boom:
            raise self.boom
        n = len(ids)
        z = np.full(6, -5.0)
        z[self.intent] = 5.0
        return RunOut(z, np.zeros((n, 13)), np.zeros((n, 2)), "cpu")


def u16_slice(text, start, end):
    """What JavaScript `text.slice(start, end)` gives: the UTF-16 units of the text."""
    units = text.encode("utf-16-le")
    return units[2 * start : 2 * end].decode("utf-16-le")


def test_S7_describe_gives_offsets_in_utf16_units():  # nlu-service S7 (FR-7)
    text = "👍 adiciona pão na lista de compras"  # the emoji is one code point and two UTF-16 units
    a, b = text.index("pão"), text.index("pão") + 3
    c, d = text.index("compras"), text.index("compras") + 7
    r = Result("add_items", 0.99, [("ITEM", a, b), ("LIST", c, d)], [])
    out = describe(text, r)
    assert [s["text"] for s in out["slots"]] == ["pão", "compras"]
    for s in out["slots"]:
        assert u16_slice(text, s["start"], s["end"]) == s["text"]
    assert out["slots"][0]["start"] == a + 1  # one unit more than the code point index
    assert out["engine"] == "bert-joint-1" and out["truncated"] is False and out["missing"] == [] and "commands" not in out


def test_S7_describe_commands_use_the_offsets_of_the_whole_text():  # nlu-service S7 (FR-7)
    text = "😀😀 põe leite na lista e tira o pão"
    leite = text.index("leite")
    pao = text.index("pão")
    r = Result("other", 0.7, [], [], [("add_items", [("ITEM", leite, leite + 5)], []), ("remove_items", [("ITEM", pao, pao + 3)], ["LIST"])])
    out = describe(text, r)
    assert out["commands"][0]["intent"] == "add_items" and out["commands"][1]["missing"] == ["LIST"]
    for c in out["commands"]:
        for s in c["slots"]:
            assert u16_slice(text, s["start"], s["end"]) == s["text"]
    assert out["commands"][0]["slots"][0]["start"] == leite + 2  # two emoji, two extra units


def test_S17_status_rules():  # nlu-service S17 (FR-11)
    ok = Result("add_items", 0.9, [], [])
    assert status_of(ok) == "classified"
    assert status_of(Result("add_items", 0.5, [], [])) == "classified"  # from 0.5 up
    assert status_of(Result("add_items", 0.49, [], [])) == "fallback"
    assert status_of(Result("other", 0.99, [], [])) == "fallback"
    assert status_of(Result("add_items", 0.9, [], [], commands=[("add_items", [], [])])) == "fallback"
    assert status_of(Result("other", None, [], [])) == "fallback"


def test_S17_a_text_with_no_word_piece_or_too_many_pieces_never_runs_the_model():  # nlu-service S17 (FR-11)
    rt = FakeRuntime()
    for text in ["​", "\u0000", " "]:  # characters that the tokenizer drops
        r = classify(text, rt)
        assert (r.intent, r.confidence, r.truncated, r.commands, r.runs) == ("other", None, False, None, 0), repr(text)
    r = classify("adiciona " + "leite " * 75 + "na lista", rt)
    assert (r.intent, r.confidence, r.truncated, r.commands, r.runs) == ("other", None, True, None, 0)
    assert rt.runs == 0


def test_a_sentence_of_other_with_one_part_has_no_commands():  # the split head says nothing: no commands
    r = classify("oi tudo bem", FakeRuntime(intent=5))
    assert r.intent == "other" and r.commands is None and r.runs == 1 and r.device == "cpu"


def test_model_unavailable_is_not_swallowed():  # nlu-service S12/S21 (FR-9, FR-13)
    with pytest.raises(ModelUnavailable):
        classify("adiciona leite", FakeRuntime(boom=ModelUnavailable("no model")))


def test_text_key_has_no_accents_lower_case_and_single_spaces():  # nlu-service FR-12
    assert text_key("  Pão  de\tAçúcar \n") == "pao de acucar"
    assert text_key("TIRA o LEITE") == "tira o leite"
    assert text_key("já") == text_key("JA") == "ja"
    assert text_key("a b") == text_key("a   b")
    assert text_key("") == ""
    assert len(text_key("áéíóú" * 100)) <= 500  # never longer than the text


def test_REV_nlu_service_r1_MNT_6_the_training_fold_and_the_text_key_agree():  # [REV-nlu-service-r1-MNT-6] nlu-service FR-12
    from nlu.joint.data import fold, splits

    train, new, real = splits()
    for text, _, _ in train[:300] + new[:100] + real:
        assert text_key(text) == fold(text), text
