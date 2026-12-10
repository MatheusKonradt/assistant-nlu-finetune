"""Writes tests/joint/fixtures/golden.json: what nlu.joint.pipeline.classify (the 8-bit joint model, on the CPU) gives for the test sentences.
The model tests compare the pipeline against it: the same word pieces, intent, slots and commands. Refresh it after a new training.

    uv run python -m nlu.joint.golden       # needs out/onnx/joint.int8.onnx (make train-joint, then make export-joint)
"""

import json
import os
import unicodedata

from nlu.joint.data import REAL, REAL_MULTI, REAL_SPLIT, split_sets, splits
from nlu.shared.words import words

FIXTURE = os.path.join(os.path.dirname(__file__), "..", "..", "..", "tests", "joint", "fixtures", "golden.json")

# Inputs where two tokenizers can differ: a decomposed accent, emoji, a non-breaking space, control characters, CJK, upper case, punctuation,
# a hyphen and an underscore, and texts that are cut at 64 word pieces.
SPECIAL = [
    unicodedata.normalize("NFD", "põe pão na lista de compras"),
    "põe leite na lista 😀", "adiciona 🍞 e leite na lista",
    "põe leite na lista", "adiciona leite\u0000 na lista", "adiciona leite\nna lista de compras", "adiciona\tleite na lista",
    "adiciona 牛奶 na lista", "ADICIONA LEITE NA LISTA", "Adicione Pão e Queijo na Lista",
    "lista: leite, ovos; pão!", "põe leite_integral na lista $5", "cria um post-it com guarda-chuva",
    "me lembra às 7h30 de ligar pro João (dentista)", "adiciona açúcar... e café",
    "adiciona " + "leite " * 75 + "na lista",
    "adiciona " + "😀" * 70,  # 70 pieces: cut at 64
]


def sentences() -> list[dict]:
    """[{"text", "set"}]: the hand-written sets, 200 generated sentences with unseen entities (100 with one command, 100 with several), and SPECIAL."""
    out, seen = [], set()

    def add(texts, kind, limit=None):
        n = 0
        for text in texts:
            if text in seen or (limit is not None and n >= limit):
                continue
            seen.add(text)
            out.append({"text": text, "set": kind})
            n += 1

    add([t for t, _, _ in REAL], "real")
    add([t for t, _, _ in REAL_SPLIT], "split")
    add([t for t, _, _ in REAL_MULTI], "multi")
    add([t for t, _, _ in splits()[1]], "generated", 100)
    add([t for t, _, kind in split_sets()[1] if kind == "multi"], "generated", 100)
    add(SPECIAL, "special")
    return out


def main():
    from nlu.joint.pipeline import classify  # imports onnxruntime: not at the top, so the list of sentences needs none of it
    from nlu.joint.runtime import Runtime
    from nlu.shared.tokenizer import MAX_LEN, encode_words

    rt = Runtime(os.environ.get("NLU_MODEL_DIR", "out/onnx"), "cpu", 4)  # the 8-bit model, on the CPU: the same engine as the tests
    rows = []
    for item in sentences():
        text = item["text"]
        ws = [w for w, _, _ in words(text)]
        enc = encode_words(ws)
        r = classify(text, rt)
        pieces = len(enc.ids) if not enc.truncated else MAX_LEN + 1  # more than MAX_LEN: the text is cut and not compared
        rows.append({
            **item,
            "word_ids": enc.ids,
            "word_map": enc.word_map,
            "words_len": pieces,
            "result": {
                "intent": r.intent, "confidence": round(r.confidence or 0.0, 4), "missing": r.missing,
                "slots": [[k, text[a:b]] for k, a, b in r.spans],
                "commands": [{"intent": ci, "slots": [[k, text[a:b]] for k, a, b in cs], "missing": cm} for ci, cs, cm in (r.commands or [])],
            },
        })
    os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
    with open(FIXTURE, "w", encoding="utf-8") as f:
        f.write('{"version":1,"model":"int8","sentences":[\n' + ",\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n]}\n")
    print(f"{len(rows)} sentences -> {os.path.normpath(FIXTURE)} ({os.path.getsize(FIXTURE) / 1e3:.0f} KB)")


if __name__ == "__main__":
    main()
