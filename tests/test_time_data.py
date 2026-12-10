"""The data of the time tagger and the hand-written test phrases (spec time-parser FR-11, S15). No model needed."""

import json
import pathlib
import random
from datetime import datetime

from nlu.time_data import TZ, generate, sample_now
from nlu.timeparse import resolve
from nlu.timeparse.lexicon import LABELS
from nlu.words import words

ROOT = pathlib.Path(__file__).resolve().parents[1]


def test_every_generated_phrase_has_a_label_for_each_word_and_gives_a_time():  # FR-11
    rows = generate(1, 1500)
    assert len(rows) == 1500 and len({r["text"] for r in rows}) == 1500
    rng = random.Random(3)
    for r in rows:
        assert [w for w, _, _ in words(r["text"])] == r["words"] and len(r["labels"]) == len(r["words"])
        assert set(r["labels"]) <= set(LABELS)
        assert resolve(r["words"], r["labels"], sample_now(rng)) is not None, r["text"]


def test_the_generation_is_the_same_for_the_same_seed_and_different_for_another():  # FR-11
    assert generate(5, 200) == generate(5, 200) and generate(5, 200) != generate(6, 200)


def test_the_templates_cover_every_kind_of_phrase():  # FR-11
    kinds = {r["template"].split("+")[0].split("_")[0] for r in generate(1, 3000)}
    assert {"rel", "dayrel", "weekday", "date", "clock", "daypart", "period"} <= kinds
    labels = {lab for r in generate(1, 3000) for lab in r["labels"]}
    assert labels == set(LABELS), set(LABELS) - labels  # every role is taught


def test_the_test_set_has_orders_that_the_train_set_does_not_have():  # FR-11
    train = {r["template"] for r in generate(1, 3000)}
    unseen = {r["template"] for r in generate(2, 1000, unseen=True) if r["template"].startswith("unseen")}
    assert unseen and not (unseen & train)


def test_the_handwritten_file_has_at_least_150_phrases_and_each_has_a_valid_time():  # FR-11
    doc = json.loads((ROOT / "tests" / "fixtures" / "time_phrases.json").read_text(encoding="utf-8"))
    now = datetime.fromisoformat(doc["now"]).astimezone(TZ)
    assert (now.year, now.month, now.day, now.hour, now.weekday()) == (2026, 11, 25, 16, 2)  # a Wednesday, 16:00 in Sao Paulo
    assert len(doc["phrases"]) >= 150 and len({p["text"] for p in doc["phrases"]}) == len(doc["phrases"])
    for p in doc["phrases"]:
        got = datetime.strptime(p["local"], "%Y-%m-%d %H:%M").replace(tzinfo=TZ)
        assert got.year in (2026, 2027, 2028), p


def test_the_training_code_never_reads_the_handwritten_file():  # FR-11
    for name in ("time_train.py", "time_data.py", "time_export.py"):
        code = (ROOT / "src" / "nlu" / name).read_text(encoding="utf-8").split('"""', 2)[2]  # without the docstring, which names the file
        assert "time_phrases" not in code and "fixtures" not in code, name
