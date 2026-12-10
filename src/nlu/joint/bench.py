"""The bench: nlu.joint.pipeline.classify (the production code) on the test sets, on each device that is available.

    uv run python -m nlu.joint.bench                    # load time, RAM, speed and accuracy, per device
    uv run python -m nlu.joint.bench --html [FILE]      # also every sentence of every test set in an HTML report (default out/report.html)

It needs the model files in NLU_MODEL_DIR (default out/onnx). The accuracy numbers are the ones of the sets that the model was trained against:
one command (hand-written and unseen), the split head, and sentences that join several commands.
"""

import os
import sys
import time

from nlu.joint.data import REAL_MULTI, REAL_SPLIT, split_sets, splits
from nlu.joint.metrics import score, split_score
from nlu.joint.pipeline import classify, split_starts
from nlu.joint.runtime import Runtime
from nlu.shared.errors import ModelUnavailable


def rss_mb() -> float:
    """The resident memory of this process, in MB."""
    with open("/proc/self/status") as f:
        for line in f:
            if line.startswith("VmRSS:"):
                return int(line.split()[1]) / 1024
    return 0.0


class Prod:
    """The shape that `evaluate` reads: (intent, confidence, spans, ms, missing, commands), from nlu.joint.pipeline.classify."""

    def __init__(self, rt: Runtime):
        self.rt = rt
        self.passes = 0

    def __call__(self, text):
        r = classify(text, self.rt)
        self.passes += r.runs
        return r.intent, r.confidence or 0.0, r.spans, r.ms["total"], r.missing, r.commands or []

    def starts(self, text):
        return split_starts(text, self.rt)


def evaluate(pipe, cases=None):
    """The accuracy of a `Prod` on the test sets (the sets of `nlu.joint.data`). With a list in `cases`, every sentence is added to it as a dict (for `report`)."""
    cases = [] if cases is None else cases
    _, new, real = splits()
    res = {}
    for name, rows in (("unseen (401)", new), ("hand-written (112)", real)):
        out = [pipe(t) for t, _, _ in rows]
        gold = [s for _, s, _ in rows]
        ok = [o[0] == i for o, (_, _, i) in zip(out, rows)]
        sc = score(gold, [o[2] for o in out])
        res[f"one command, {name}"] = {"intent right": sum(ok) / len(rows), "slots F1": sc["all"]["f1"], "intent and slots all right": sum(a and set(o[2]) == set(g) for a, o, g in zip(ok, out, gold)) / len(rows)}
        for (t, g, i), o, a in zip(rows, out, ok):
            cases.append({"set": f"one command, {name}", "text": t, "ok": a and set(o[2]) == set(g),
                          "want": f"{i} {_slots(t, g)}", "got": f"{o[0]} {_slots(t, o[2])}" + (f" missing={o[4]}" if o[4] else "")})
    for name, rows in (("unseen (400)", split_sets()[1]), ("hand-written (29)", REAL_SPLIT), ("joined (60)", [(t, s, "multi") for t, s, _ in REAL_MULTI])):
        gold = [[a for _, a, _ in s] for _, s, _ in rows]
        got = [pipe.starts(t) for t, _, _ in rows]
        sc = split_score(gold, got)
        res[f"split, {name}"] = {"starts exactly right": sc["exact"], "finds 2+ commands: precision": sc["multi_precision"], "recall": sc["multi_recall"]}
        for (t, _, _), g, o in zip(rows, gold, got):
            cases.append({"set": f"split, {name}", "text": t, "ok": g == o, "want": _marked(t, g), "got": _marked(t, o)})
    found = right = 0
    for text, _, commands in REAL_MULTI:
        out = pipe(text)
        found += len(out[5]) == len(commands)
        good = [(i, set(s)) for i, s in commands] == [(i, set(s)) for i, s, _ in out[5]]
        right += good
        cases.append({"set": "several commands, joined (60)", "text": text, "ok": good,
                      "want": " | ".join(f"{i} {_slots(text, s)}" for i, s in commands), "got": " | ".join(f"{i} {_slots(text, s)}" for i, s, _ in out[5]) or "(no commands)"})
    n = len(REAL_MULTI)
    res["several commands, joined (60)"] = {"right number of commands": found / n, "every command right": right / n}
    return res


def _slots(text, spans):
    return "[" + ", ".join(f"{k}={text[a:b]!r}" for k, a, b in sorted(spans, key=lambda x: x[1])) + "]"


def _marked(text, starts):
    """The text with a bar before each word that starts a command."""
    out, last = "", 0
    for p in sorted(starts):
        out += text[last:p] + "\u2502"
        last = p
    return out + text[last:]


def report(cases, path):
    """Write all the cases to one HTML file: a table per test set, failures first, with a filter."""
    import html
    sets = list(dict.fromkeys(c["set"] for c in cases))
    parts = []
    for name in sets:
        rows = [c for c in cases if c["set"] == name]
        bad = [c for c in rows if not c["ok"]]
        body = "".join(
            f'<tr class="{"ok" if c["ok"] else "bad"}"><td>{"ok" if c["ok"] else "FAIL"}</td><td>{html.escape(c["text"])}</td>'
            f'<td>{html.escape(c["want"])}</td><td>{html.escape(c["got"])}</td></tr>'
            for c in sorted(rows, key=lambda c: c["ok"]))
        parts.append(f'<h2>{html.escape(name)}: {len(rows) - len(bad)}/{len(rows)} right, {len(bad)} failed</h2>'
                     f'<table><tr><th></th><th>sentence</th><th>expected</th><th>got</th></tr>{body}</table>')
    total_bad = sum(not c["ok"] for c in cases)
    page = f"""<!doctype html><html lang="en"><meta charset="utf-8"><title>Joint model report</title>
<style>body{{font:14px system-ui,sans-serif;margin:24px;max-width:1300px}}table{{border-collapse:collapse;width:100%;margin-bottom:24px}}
td,th{{border:1px solid #8884;padding:4px 8px;text-align:left;vertical-align:top;font-family:ui-monospace,monospace;font-size:12px}}
tr.bad td:first-child{{background:#c33;color:#fff}}tr.ok td:first-child{{background:#2a7;color:#fff}}tr.bad{{background:#c332}}
body.only-bad tr.ok{{display:none}}</style>
<h1>Joint model report</h1><p>{len(cases) - total_bad}/{len(cases)} right, {total_bad} failed.
<label><input type="checkbox" onchange="document.body.classList.toggle('only-bad',this.checked)"> only failures</label></p>
{"".join(parts)}</html>"""
    with open(path, "w", encoding="utf-8") as f:
        f.write(page)


def speed(pipe_factory, threads):
    """Median and p95 in ms for one command and for several, and the body passes for each sentence."""
    _, _, real = splits()
    pipe = pipe_factory(threads)
    pipe("adiciona leite na lista")
    out = {}
    for name, texts in (("one command", [t for t, _, _ in real]), ("two or three commands", [t for t, _, _ in REAL_MULTI])):
        ms, before = [], pipe.passes
        for t in texts:
            ms.append(pipe(t)[3])
        ms.sort()
        out[name] = {"median ms": ms[len(ms) // 2], "p95 ms": ms[int(len(ms) * 0.95)], "body passes per sentence": (pipe.passes - before) / len(texts)}
    return out


def available(model_dir: str) -> list[str]:
    """The devices of the runtime that have their file now (the GPU also needs its device node)."""
    return Runtime(model_dir, "auto", 4).usable()


def main(argv: list[str]) -> int:
    model_dir = os.environ.get("NLU_MODEL_DIR", "out/onnx")
    devices = available(model_dir)
    if not devices:
        print(f"no model file in {model_dir}: train and export first (make train-joint export-joint)")
        return 1
    html = None
    if "--html" in argv:
        i = argv.index("--html")
        html = argv[i + 1] if i + 1 < len(argv) else "out/report.html"
    for device in devices:
        before, t0 = rss_mb(), time.perf_counter()
        rt = Runtime(model_dir, device, 4)
        pipe = Prod(rt)
        try:
            pipe("adiciona leite na lista")  # loads the session
        except ModelUnavailable as e:  # for example a GPU node without a working driver
            print(f"== {device}: not usable here ({str(e).splitlines()[0][:140]})")
            continue
        print(f"== {device}: load {time.perf_counter() - t0:.2f} s, RAM added {rss_mb() - before:.0f} MB")
        found = [] if html else None
        res = evaluate(pipe, found)
        for group, metrics in res.items():
            print(f"  {group}")
            for metric, v in metrics.items():
                print(f"    {metric:60} {v:8.1%}")
        for threads in (2, 4):
            for name, m in speed(lambda t: Prod(Runtime(model_dir, device, t)), threads).items():
                print(f"  {threads} threads, {name}: " + ", ".join(f"{k} {v:.1f}" for k, v in m.items()))
        print(f"  RAM of the process after the run: {rss_mb():.0f} MB")
        if html:
            report(found, html if len(devices) == 1 else html.replace(".html", f".{device}.html"))
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
