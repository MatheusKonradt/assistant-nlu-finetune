"""Training and export share the code of the pipeline (nlu-service S6, FR-6). Needs the `train` group (torch): skipped without it."""

import pytest


def test_S6_training_uses_the_labels_and_words_of_the_pipeline():  # nlu-service S6 (FR-6)
    pytest.importorskip("torch")
    pytest.importorskip("transformers")
    import nlu.data as data
    import nlu.export  # noqa: F401
    import nlu.labels as labels
    import nlu.pipeline as pipeline
    import nlu.train as train
    import nlu.words as words

    assert train.INTENTS is labels.INTENTS and train.LABELS is labels.LABELS and train.SPLIT_LABELS is labels.SPLIT_LABELS
    assert pipeline.INTENTS is labels.INTENTS and pipeline.LABELS is labels.LABELS
    assert train.words is words.words and data.words is words.words and pipeline.words is words.words
    assert train.bio is words.bio


def test_the_training_data_has_every_label_of_the_pipeline():  # nlu-service S6 (FR-6)
    from nlu.data import joint_train
    from nlu.labels import INTENTS, SLOTS

    rows = joint_train()
    assert {r["intent"] for r in rows if r["intent"]} == set(INTENTS)
    kinds = {k for r in rows if r["slots"] for k, _, _ in r["slots"]}
    assert kinds == set(SLOTS)
