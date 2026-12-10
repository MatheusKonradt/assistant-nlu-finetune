"""The time parser on its test sets: exact results and speed (spec time-parser FR-12). Called by `make bench`; the model tests use the same functions.

    uv run python -m nlu.time.bench                # needs out/onnx/time.int8.onnx

Two sets: phrases that the generator makes with a new seed (and the orders that the train set does not have), and the hand-written phrases of
`tests/time/fixtures/phrases.json`. A phrase is right when its due time is exactly the one of the gold: for the generated ones the gold is the
date code on the gold labels; for the hand-written ones it is the time that a person wrote.
"""

import json
import os
import pathlib
import random
import sys
import time
from datetime import datetime

from nlu.shared.words import words
from nlu.time import TimeRuntime, resolve
from nlu.time.data import TZ, generate, sample_now

FIXTURE = pathlib.Path(__file__).resolve().parents[3] / "tests" / "time" / "fixtures" / "phrases.json"
TEST_SEED, TEST_ROWS = 2, 2000


def evaluate_generated(rt: TimeRuntime, n: int = TEST_ROWS, seed: int = TEST_SEED) -> dict:
    """{rows, exact, unseen_rows, unseen_exact, wrong: [(text, gold due, got due)]} on `n` generated phrases of a new seed."""
    rng = random.Random(seed + 100)
    out = {"rows": 0, "exact": 0, "unseen_rows": 0, "unseen_exact": 0, "wrong": []}
    for r in generate(seed, n, unseen=True):
        now = sample_now(rng)
        gold = resolve(r["words"], r["labels"], now)
        got = resolve(r["words"], rt.tag(r["words"]), now)
        right = gold is not None and got is not None and gold.due_at == got.due_at
        out["rows"] += 1
        out["exact"] += right
        if r["template"].startswith("unseen"):
            out["unseen_rows"] += 1
            out["unseen_exact"] += right
        elif not right and len(out["wrong"]) < 20:
            out["wrong"].append((r["text"], None if gold is None else str(gold.local), None if got is None else str(got.local)))
    return out


def evaluate_handwritten(rt: TimeRuntime, path: pathlib.Path = FIXTURE) -> dict:
    """{rows, exact, wrong: [(text, wanted, got)]} on the phrases that a person wrote, with the `now` of the file."""
    doc = json.loads(path.read_text(encoding="utf-8"))
    now = datetime.fromisoformat(doc["now"]).astimezone(TZ)
    out = {"rows": 0, "exact": 0, "wrong": []}
    for row in doc["phrases"]:
        ws = [w for w, _, _ in words(row["text"])]
        got = resolve(ws, rt.tag(ws), now)
        shown = None if got is None else got.local.strftime("%Y-%m-%d %H:%M")
        out["rows"] += 1
        out["exact"] += shown == row["local"]
        if shown != row["local"]:
            out["wrong"].append((row["text"], row["local"], shown))
    return out


def latency(rt: TimeRuntime, n: int = 200) -> dict:
    """Milliseconds for one phrase on the CPU: {p50, p95}."""
    phrases = [r["words"] for r in generate(9, n)]
    rt.tag(phrases[0])  # the first call loads the file
    ms = []
    for ws in phrases:
        t0 = time.perf_counter()
        rt.tag(ws)
        ms.append((time.perf_counter() - t0) * 1000)
    ms.sort()
    return {"p50": ms[len(ms) // 2], "p95": ms[int(len(ms) * 0.95)]}


def main() -> int:
    rt = TimeRuntime(os.environ.get("NLU_MODEL_DIR", "out/onnx"), int(os.environ.get("NLU_THREADS", "4")))
    try:
        t0 = time.perf_counter()
        rt.tag(["amanhã"])
        print(f"== time: load {time.perf_counter() - t0:.2f} s")
    except Exception as e:
        print(f"== time: not usable here ({type(e).__name__}: {str(e)[:100]})")
        return 1
    g, h, lat = evaluate_generated(rt), evaluate_handwritten(rt), latency(rt)
    print(f"generated   {g['exact']}/{g['rows']} exact ({100 * g['exact'] / g['rows']:.1f}%), unseen orders {g['unseen_exact']}/{g['unseen_rows']}")
    print(f"handwritten {h['exact']}/{h['rows']} exact ({100 * h['exact'] / h['rows']:.1f}%)")
    print(f"latency     p50 {lat['p50']:.1f} ms, p95 {lat['p95']:.1f} ms (CPU)")
    for text, want, got in h["wrong"][:30]:
        print(f"  wrong: {text!r}: wanted {want}, got {got}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
