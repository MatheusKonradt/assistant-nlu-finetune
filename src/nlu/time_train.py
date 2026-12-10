"""Train the tagger of the time parser: one BERTimbau body and one output layer, one role label for each word (spec time-parser FR-10, FR-11).

    uv run --group train python -m nlu.time_train      # out/time (about 1 minute on an RTX 4060)
    uv run --group train python -m nlu.time_export     # out/onnx/time.int8.onnx

The phrases are generated (nlu.time_data) and never come from the hand-written test file `tests/fixtures/time_phrases.json`.
Needs the `train` dependency group (torch).
"""

import os

import torch
from torch import nn
from transformers import AutoTokenizer, BertModel, BertPreTrainedModel, Trainer, TrainingArguments, set_seed

from nlu.time_data import generate
from nlu.timeparse.lexicon import LABELS

BASE = "neuralmind/bert-base-portuguese-cased"
OUT = "out/time"
TRAIN_SEED, TRAIN_ROWS = 1, 14000


class Tagger(BertPreTrainedModel):
    def __init__(self, config):
        super().__init__(config)
        self.bert = BertModel(config, add_pooling_layer=False)
        self.drop = nn.Dropout(config.hidden_dropout_prob)
        self.tags = nn.Linear(config.hidden_size, len(LABELS))  # one matrix over the 768 numbers of the vector of each word piece
        self.post_init()

    def forward(self, input_ids, attention_mask, token_type_ids, labels=None):
        h = self.drop(self.bert(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).last_hidden_state)
        scores = self.tags(h)
        loss = None
        if labels is not None:
            loss = nn.functional.cross_entropy(scores.reshape(-1, scores.shape[-1]), labels.reshape(-1), ignore_index=-100)
        return {"loss": loss, "tags": scores}


def rows(tok, data):
    out = []
    for r in data:
        enc = tok(r["words"], is_split_into_words=True, truncation=True, max_length=64)
        gold, prev, labels = r["labels"], None, []
        for word_id in enc.word_ids():  # the label of a word is on its first piece
            labels.append(-100 if word_id is None or word_id == prev else LABELS.index(gold[word_id]))
            prev = word_id
        out.append({"input_ids": enc["input_ids"], "token_type_ids": enc["token_type_ids"], "attention_mask": enc["attention_mask"], "labels": labels})
    return out


def collator(tok):
    def collate(batch):
        enc = tok.pad([{k: r[k] for k in ("input_ids", "token_type_ids", "attention_mask")} for r in batch], return_tensors="pt")
        n = enc["input_ids"].shape[1]
        return {**enc, "labels": torch.tensor([r["labels"] + [-100] * (n - len(r["labels"])) for r in batch])}
    return collate


def train():
    set_seed(7)
    tok = AutoTokenizer.from_pretrained(BASE)
    model = Tagger.from_pretrained(BASE)
    freeze = int(os.environ.get("TIME_FREEZE_LAYERS", "0"))  # a GPU that another program shares: train only the top layers (embeddings and the first N frozen)
    if freeze:
        for part in (model.bert.embeddings, *model.bert.encoder.layer[:freeze]):
            for prm in part.parameters():
                prm.requires_grad = False
    args = TrainingArguments(
        output_dir=f"{OUT}/trainer", num_train_epochs=4, per_device_train_batch_size=32, learning_rate=3e-5, weight_decay=0.01, warmup_steps=0.1,
        bf16=torch.cuda.is_available(), save_strategy="no", report_to="none", logging_steps=50, seed=7, disable_tqdm=True, remove_unused_columns=False,
    )  # fmt: skip
    Trainer(model=model, args=args, train_dataset=rows(tok, generate(TRAIN_SEED, TRAIN_ROWS)), data_collator=collator(tok)).train()
    model.save_pretrained(OUT)
    tok.save_pretrained(OUT)


if __name__ == "__main__":
    train()
