"""Train the joint model: one BERTimbau body and three output layers (intent, slots, split).

    uv run --group train python -m nlu.joint.train      # out/joint (about 30 s on an RTX 4060)
    uv run --group train python -m nlu.joint.export     # out/onnx/joint.onnx and joint.int8.onnx

The intent head reads the [CLS] vector, the slot and split heads read the vector of each word piece. The loss is the sum of the losses of the
heads that have a label for the row (data.generate_joint); the others are skipped (-100). The input is the list of words for all three heads.
Needs the `train` dependency group (torch). The labels and the words are the ones of the pipeline that serves the model.
"""


import torch
from torch import nn
from transformers import AutoTokenizer, BertModel, BertPreTrainedModel, Trainer, TrainingArguments, set_seed

from nlu.joint.data import joint_train
from nlu.joint.labels import INTENTS, LABELS, SPLIT_LABELS
from nlu.shared.words import bio, words

BASE = "neuralmind/bert-base-portuguese-cased"
OUT, ONNX = "out/joint", "out/onnx"


class Joint(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.drop = nn.Dropout(config.hidden_dropout_prob)
        # The three heads: each is one matrix over the 768 numbers of a vector.
        self.intent = nn.Linear(config.hidden_size, len(INTENTS))
        self.slots = nn.Linear(config.hidden_size, len(LABELS))
        self.split = nn.Linear(config.hidden_size, len(SPLIT_LABELS))
        self.post_init()

    def forward(self, input_ids, attention_mask, token_type_ids, labels_intent=None, labels_slots=None, labels_split=None):
        h = self.drop(self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state)
        out = {"intent": self.intent(h[:, 0]), "slots": self.slots(h), "split": self.split(h), "loss": None}
        for head, labels in (("intent", labels_intent), ("slots", labels_slots), ("split", labels_split)):
            if labels is not None and (labels != -100).any():  # a batch with no label for a head adds nothing (and the mean of nothing is nan)
                loss = nn.functional.cross_entropy(out[head].reshape(-1, out[head].shape[-1]), labels.reshape(-1), ignore_index=-100)
                out["loss"] = loss if out["loss"] is None else out["loss"] + loss
        return out


def piece_labels(enc, text, spans, names):
    """One label for each word piece: the label of its word on the first piece, -100 on the others. spans None = unknown: all -100."""
    if spans is None:
        return [-100] * len(enc["input_ids"])
    gold, prev, out = bio(text, spans), None, []
    for word_id in enc.word_ids():
        out.append(-100 if word_id is None or word_id == prev else names.index(gold[word_id]))
        prev = word_id
    return out


def rows(tok):
    out = []
    for r in joint_train():
        enc = tok([w for w, _, _ in words(r["text"])], is_split_into_words=True, truncation=True, max_length=64)
        out.append({
            "input_ids": enc["input_ids"], "token_type_ids": enc["token_type_ids"], "attention_mask": enc["attention_mask"],
            "labels_intent": INTENTS.index(r["intent"]) if r["intent"] else -100,
            "labels_slots": piece_labels(enc, r["text"], r["slots"], LABELS),
            "labels_split": piece_labels(enc, r["text"], r["cmd"], SPLIT_LABELS),
        })
    return out


def collator(tok):
    def collate(batch):
        enc = tok.pad([{k: r[k] for k in ("input_ids", "token_type_ids", "attention_mask")} for r in batch], return_tensors="pt")
        n = enc["input_ids"].shape[1]
        pad = lambda key: torch.tensor([r[key] + [-100] * (n - len(r[key])) for r in batch])
        return {**enc, "labels_intent": torch.tensor([r["labels_intent"] for r in batch]), "labels_slots": pad("labels_slots"), "labels_split": pad("labels_split")}
    return collate


def train():
    set_seed(7)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = Joint.from_pretrained(BASE)
    args = TrainingArguments(
        output_dir=f"{OUT}/trainer", num_train_epochs=4, per_device_train_batch_size=32, learning_rate=3e-5,
        weight_decay=0.01, warmup_steps=0.1, bf16=torch.cuda.is_available(), save_strategy="no", report_to="none",
        logging_steps=25, seed=7, disable_tqdm=True, remove_unused_columns=False,
    )
    Trainer(model=model, args=args, train_dataset=rows(tok), data_collator=collator(tok)).train()
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)


if __name__ == "__main__":
    train()
