# CLAUDE.md

Fine-tuning of BERTimbau (`neuralmind/bert-base-portuguese-cased`) for a Portuguese personal assistant (shopping lists, notes, reminders). Two models: a **joint model** (intent, slots, split) and a **time tagger** (the role of each word of a time phrase). Training, ONNX export, inference, bench and tests share one Python package, `src/nlu`, so training and inference use the same labels, words and rules. Read `README.md` for the measured results and the known errors.

This repo was cut out of a larger app (a chat assistant with a web service). The service, its API client and the optional language model are not here. Portuguese only.

## Commands

A `uv` project (Python 3.11+). The `train` dependency group has torch (about 5 GB); the first `make train-joint` installs it. A GPU helps (an RTX 4060 trains the joint model in about 30 s), a CPU works but is slow.

```bash
make run TEXT="me lembra de pagar a luz amanhã às 9"   # the trained models on one text: intent, slots, commands, times. No TEXT: interactive prompt
                              # ARGS="--json | --device cpu | --now 2026-11-25T16:00 | --verbose | --model-dir DIR"
make test                     # unit tests: no model, no network (about 10 s). Run before every commit
make lint                     # ruff check src tests
make train-joint              # joint model -> out/joint
make export-joint             # out/onnx/joint.onnx (32-bit, for OpenVINO on an Intel GPU) and joint.int8.onnx (8-bit, for onnxruntime on the CPU)
make train-time               # time tagger -> out/time. TIME_FREEZE_LAYERS=6 trains only the top layers (less GPU memory)
make export-time              # out/onnx/time.int8.onnx
make test-model               # tests marked `model`: parity with tests/joint/fixtures/golden.json, speed, memory (skipped without out/onnx)
make bench                    # load time, RAM, speed and accuracy on every test set, per device; then the time parser
make golden                   # write tests/joint/fixtures/golden.json again from the current model (after a new training)
uv run python -m nlu.joint.bench --html   # also every test sentence, gold and predicted, in out/report.html
```

`NLU_MODEL_DIR` (default `out/onnx`) is where inference, `test-model` and `bench` read the ONNX files. `out/` is not in git.

## The base model

Both models start from BERTimbau Base: [`neuralmind/bert-base-portuguese-cased`](https://huggingface.co/neuralmind/bert-base-portuguese-cased) on the Hugging Face Hub (public, no account or token needed). The name is `BASE` in `joint/train.py` and `time/train.py`.

- **Automatic:** `make train-joint` and `make train-time` call `from_pretrained(BASE)`, which downloads the model on the first run. Nothing else to do.
- **Where it goes:** the Hugging Face cache, `~/.cache/huggingface/hub/models--neuralmind--bert-base-portuguese-cased` (about 850 MB: `config.json`, `vocab.txt`, the tokenizer files, and the weights as `pytorch_model.bin` and `model.safetensors`). Set `HF_HOME` to move the cache (for example to a bigger disk).
- **Download first** (for example before you go offline). The `hf` command comes with the `train` group:

  ```bash
  uv run --group train hf download neuralmind/bert-base-portuguese-cased
  ```

  Then train with no network: `HF_HUB_OFFLINE=1 make train-joint`.
- **From a local folder:** download to a folder (`hf download neuralmind/bert-base-portuguese-cased --local-dir models/bertimbau`) and set `BASE` to that path in both training files. Do not commit the folder.
- **Inference does not need the base model:** the ONNX files hold the fine-tuned weights, and `src/nlu/shared/tokenizer.json` (committed) is the BERTimbau vocabulary. `make test` needs no download at all.

To try another base model, change `BASE` in both files. A model with another vocabulary also needs a new `src/nlu/shared/tokenizer.json`: after `make train-joint`, copy `out/joint/tokenizer.json` (the training saves the fast tokenizer there) to `src/nlu/shared/tokenizer.json`. Then `make export-joint golden test-model`.

## Architecture

```
src/nlu/
  shared/        code that both models use. It imports nothing from joint/ or time/
    words.py       words(text) (the word split for training and inference), bio(), decode(), locate()
    tokenizer.py   WordPiece from the committed tokenizer.json (inference does not need transformers)
    textkey.py     fold(), text_key(): lower case, no accents (keys for dedup and the lexicon)
    errors.py      ModelUnavailable: no model file can run
  joint/         the joint model
    labels.py      INTENTS, SLOTS, BIO LABELS, SPLIT_LABELS, INTENT_SLOTS (which slot types each intent may have)
    data.py        the generated training and test data (see "Training data")
    train.py       class Joint (BERT body + 3 linear heads) and the Trainer run -> out/joint
    export.py      ONNX export and 8-bit quantization -> out/onnx/joint.onnx, joint.int8.onnx
    runtime.py     Runtime: loads the ONNX files, picks a device (Intel GPU via OpenVINO, else CPU via onnxruntime), reloads changed files
    pipeline.py    classify(text, runtime) -> Result: the one inference function (bench, tests and run call it)
    rules.py       apply_rules (fixes after the heads), cut / split_commands (multi-command sentences)
    metrics.py     span precision, recall, F1; split scores
    bench.py       accuracy and speed on the test sets, per device
    golden.py      writes tests/joint/fixtures/golden.json
  time/          the time tagger
    labels.py      LABELS: the role of a word in a time phrase
    lexicon.py     the time words (numbers, units, weekdays, months, day parts)
    data.py        the generated phrases (class Gen, generate())
    train.py       class Tagger (BERT body + 1 linear head) and the Trainer run -> out/time
    export.py      ONNX export, 8 bits -> out/onnx/time.int8.onnx
    runtime.py     TimeRuntime: loads time.int8.onnx (CPU), tag(words) -> labels
    resolve.py     resolve(words, labels, now) -> Parsed: the date code (plain code, pure)
    pipeline.py    parse(text, now) -> Parsed | None: the one inference function
    bench.py       exact results on the generated and the hand-written sets, speed
  run.py         make run: joint classify + time parse on one text, printed for a person or as JSON (--json)
tests/
  conftest.py    the `model` marker (skipped without out/onnx) and the cpu_runtime fixture
  joint/         test_<module>.py for joint/, fixtures/golden.json
  time/          test_<module>.py for time/, fixtures/phrases.json
  test_run.py
```

### Naming rules

Follow these when you add a file or a model.

- **One folder per model** under `src/nlu/`, named after the model (`joint`, `time`). Its make targets are `train-<model>` and `export-<model>`, its training output is `out/<model>`, its ONNX files go in `out/onnx`.
- **The same file name for the same step** in every model folder: `labels.py`, `data.py`, `train.py`, `export.py`, `runtime.py`, `pipeline.py`, `bench.py`. A file that only one model needs gets a name for what it does (`rules.py`, `resolve.py`), never a model prefix (no `time_data.py`).
- **`pipeline.py` is the entry point** of a model: one public inference function (`classify`, `parse`). Callers outside the folder use it, not the runtime internals.
- **`shared/`** holds code that two models use. A model folder may import `shared/`; `shared/` never imports a model folder; a model folder never imports another model folder. Code that starts in one model and is then needed by another moves to `shared/`.
- **Tests mirror the source**: `src/nlu/<model>/<module>.py` is tested in `tests/<model>/test_<module>.py`. Fixtures of a model are in `tests/<model>/fixtures/`. A test that needs the ONNX files is marked `@pytest.mark.model`.
- **Run a module** with `python -m nlu.<model>.<module>` (for example `python -m nlu.joint.bench --html`).

### Model heads

See the diagram in `README.md` ("Model heads"): both models are one BERTimbau body (768 numbers per word piece) with linear heads on top.

### The joint model

One BERT body, three heads (`joint/train.py`, `class Joint`):

- **intent** reads the `[CLS]` vector: `add_items`, `remove_items`, `show_list`, `set_reminder`, `create_note`, `other`.
- **slots** reads each word piece: BIO labels for `ITEM`, `QTY`, `LIST`, `TIME`, `TASK`, `NOTE`.
- **split** reads each word piece: `B-CMD` on the first word of each command.

The input is the word list of `shared/words.py` `words(text)` (`is_split_into_words=True`). Only the first piece of a word has a label; the other pieces are -100. A row has labels only for the heads it can teach; a head with no label is -100 and adds no loss. The loss is the sum of the losses of the heads.

Inference (`pipeline.classify`): one run gives all three score sets. If the intent is not `other`, the slot scores get -inf on the labels that `INTENT_SLOTS` does not allow for that intent, then `rules.apply_rules` runs. If the intent is `other` and split marks two or more starts, the sentence is cut (`rules.split_commands`) and each part runs again; the parts go in `Result.commands`. `pipeline.status_of` gives `classified` only for one command with a confidence of at least `THRESHOLD` (0.5); everything else is `fallback` (in the full app, a bigger model or a person handles it).

### The time tagger

A token classifier (`time/train.py`, `class Tagger`) with the labels of `time/labels.py` (`REL`, `NUM`, `UNIT`, `DAYREL`, `WEEKDAY`, `CLOCK_H`, `CLOCK_M`, `DAYPART`...). The model only labels words. `time/resolve.py` reads the values with the lexicon and builds the datetime from `now` and the time zone `America/Sao_Paulo`. The model never writes a date. `time/pipeline.py` `parse(text, now)` is the entry point; it returns `None` when the phrase is no time.

## Training data

All training data is generated by code. There is no dataset file, and no real user text.

### Joint model (`joint/data.py`)

- `POOLS["train"]` and `POOLS["new"]`: the entities (items, quantities, lists, times, tasks, notes, and plain words for `other`). `train` is for training; `new` is only for the unseen-entities test set. Never put a word in both.
- `FRAMES[intent]`: sentence templates with placeholders. `{ITEM}` one item, `{ITEMS}` one to three, `{QITEM}` an item with a quantity, `{LIST}` "lista" or "lista de X", `{TIME}`, `{TASK}`, `{NOTE}`. Only in `other`: `{NAME}` `{WHEN}` `{COND}` `{ROOM}` `{PLACE}` `{MUSIC}` `{COUNTRY}` `{WORD}` `{EVENT}` `{A}` `{B}` (plain text, no span). The spans come from the frames, so the labels are exact.
- `WEIGHTS`: the share of each intent. `JOINT_SHARE`: one command / several commands / no command. `ARTICLE_RATE`: how many item mentions get an article ("o leite").
- `joint_train()` builds the training rows and removes every sentence that is in a test set.
- Test sets: `_REAL` (hand-written sentences for intent and slots), `_SPLIT_MULTI` / `_SPLIT_SINGLE` / `_SPLIT_NONE` (hand-written split cases), and `REAL_MULTI` (hand-written commands joined by `JOINERS`).

To add training data:

1. A new phrasing of an intent: add a frame to `FRAMES[intent]`.
2. New words: add them to `POOLS["train"]`. Add a few others to `POOLS["new"]` so the unseen test grows too.
3. A new slot type or intent: change `joint/labels.py` (`SLOTS`, `INTENTS`, `INTENT_SLOTS`), add the placeholder in `_fill`, add frames, and add hand-written test rows to `_REAL`. The number of labels changes the size of the heads, so train again from the base model.
4. A hand-written test sentence: add it to `_REAL` as `(intent, text, [(slot, value), ...])`, values in order of appearance (`locate` finds the offsets). Do not add it to the frames: it is a test.
5. Run `make test` (the tests check that every label is in the data, that the spans fit the words, and that no test sentence is in training). Then `make train-joint export-joint golden test-model bench`, and compare the bench with the numbers before the change.

### Time tagger (`time/data.py`)

- `class Gen` builds a phrase as a list of pieces: `p(text, label)` gives a text and one label for each of its words. Methods: `relative`, `dayrel`, `weekday`, `date`, `period`, `clock`, `daypart`; `phrase()` picks a kind by weight and combines them. `style()` drops accents or changes case, as people write.
- `generate(seed, n, unseen=False)` checks each phrase: the words and the labels must have the same count, every label must be in `LABELS`, and `resolve` must give a time. A template that breaks this stops the generation.
- Training: `generate(TRAIN_SEED, TRAIN_ROWS)` in `time/train.py`. Test: a new seed with `unseen=True` (word orders the train set does not have).
- `tests/time/fixtures/phrases.json`: hand-written phrases and the local time each one means for `now` = Wednesday 2026-11-25 16:00. **It is never used for training**; a test fails if the training code names it.

To add time phrases: add a form to a `Gen` method (or a new kind in `phrase()`). A new word must also go in `time/lexicon.py`, or `resolve` cannot read it. A new label goes in `time/labels.py` and in `time/resolve.py`. Then `make test`, `make train-time export-time`, `make bench`.

## Rules for changes

- Do not train or tune on a test set. The first 79 hand-written sentences in `_REAL` already guided data fixes, so they are no longer a clean test; for a clean measure, write new sentences after the data change.
- Training and inference must share the model's `labels.py`, `shared/words.py` and `shared/tokenizer.py`. Do not copy them.
- `joint/export.py` and `time/export.py` pass the inputs to `torch.onnx.export` by position (`input_ids`, `attention_mask`, `token_type_ids`). A wrong order does not fail: the model runs and gives wrong answers. After an export, run `make test-model`.
- After a new training, run `make golden` and commit `tests/joint/fixtures/golden.json`, else `make test-model` fails on purpose.
- Keep the seeds fixed (`set_seed(7)`, the data seeds). A result must be the same on the next run.
- Commit no model files and nothing from `out/`.
