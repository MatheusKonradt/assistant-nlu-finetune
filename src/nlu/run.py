"""Run the trained models on a text and show the result: intent, confidence, status, slots, the commands of a multi-command sentence,
and the date and time of each TIME slot (the time tagger).

    uv run python -m nlu.run "me lembra de pagar a luz amanhã às 9"     # one text
    uv run python -m nlu.run                                            # an interactive prompt: one text per line, an empty line or Ctrl-D ends
    uv run python -m nlu.run --json "adiciona leite na lista"           # the same result as JSON

Options: --device auto|gpu|cpu (default auto: the Intel GPU when it works, else the CPU), --model-dir DIR (default $NLU_MODEL_DIR, else out/onnx),
--now "2026-11-25T16:00" (the `now` of the time parser, in America/Sao_Paulo; default the current time), --json, --verbose (show the runtime logs).
"""

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from zoneinfo import ZoneInfo

from nlu.joint.pipeline import Result, classify, status_of
from nlu.joint.runtime import Runtime
from nlu.shared.errors import ModelUnavailable
from nlu.shared.words import Span
from nlu.time.pipeline import parse
from nlu.time.runtime import TimeRuntime

TZ = ZoneInfo("America/Sao_Paulo")


def _slots(text: str, spans: list[Span]) -> list[dict]:
    return [{"type": k, "text": text[a:b], "start": a, "end": b} for k, a, b in spans]


def _times(text: str, spans: list[Span], now: datetime, time_rt: TimeRuntime) -> list[dict]:
    """The time of every TIME slot. `time` is None when the phrase is no time, `error` is set when the time model is missing."""
    out = []
    for k, a, b in spans:
        if k != "TIME":
            continue
        phrase = text[a:b]
        try:
            parsed = parse(phrase, now, runtime=time_rt)
        except ModelUnavailable:
            out.append({"text": phrase, "time": None, "error": f"no time model ({time_rt.path}): make train-time export-time"})
            continue
        if parsed is None:
            out.append({"text": phrase, "time": None})
        else:
            out.append({"text": phrase, "time": parsed.local.strftime("%Y-%m-%d %H:%M %a"), "date_only": parsed.date_only, "defaulted": list(parsed.defaulted)})
    return out


def result_dict(text: str, r: Result, now: datetime, time_rt: TimeRuntime) -> dict:
    """The result of one text as plain data (what --json prints)."""
    d = {
        "text": text,
        "intent": r.intent,
        "confidence": None if r.confidence is None else round(r.confidence, 4),
        "status": status_of(r),
        "slots": _slots(text, r.spans),
        "missing": r.missing,
        "times": _times(text, r.spans, now, time_rt),
        "device": r.device,
        "ms": round(r.ms["total"], 1),
    }
    if r.truncated:
        d["truncated"] = True
    if r.commands:
        d["commands"] = [{"intent": i, "slots": _slots(text, s), "missing": m, "times": _times(text, s, now, time_rt)} for i, s, m in r.commands]
    return d


def _show_slots(slots: list[dict], times: list[dict], indent: str) -> list[str]:
    lines = []
    by_text = {t["text"]: t for t in times}
    for s in slots:
        line = f"{indent}{s['type']:<5} {s['text']!r}"
        t = by_text.get(s["text"]) if s["type"] == "TIME" else None
        if t:
            line += f"  -> {t['error']}" if t.get("error") else f"  -> {t['time'] or 'not a time'}"
            if t.get("defaulted"):
                line += f" (defaulted: {', '.join(t['defaulted'])})"
        lines.append(line)
    return lines


def show(d: dict) -> str:
    """The result as text for a person."""
    conf = "-" if d["confidence"] is None else f"{d['confidence']:.3f}"
    lines = [f"intent  {d['intent']}  (confidence {conf}, {d['status']}, {d['device'] or 'no device'}, {d['ms']} ms)"]
    lines += _show_slots(d["slots"], d["times"], "  ")
    if d["missing"]:
        lines.append(f"  missing: {', '.join(d['missing'])}")
    for n, c in enumerate(d.get("commands") or [], 1):
        lines.append(f"command {n}: {c['intent']}")
        lines += _show_slots(c["slots"], c["times"], "  ")
        if c["missing"]:
            lines.append(f"  missing: {', '.join(c['missing'])}")
    if d.get("truncated"):
        lines.append("  (the text was too long: the end was cut)")
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nlu.run", description="Run the trained models on a text.")
    ap.add_argument("text", nargs="*", help="the text; with none, an interactive prompt starts")
    ap.add_argument("--device", choices=["auto", "gpu", "cpu"], default=os.environ.get("NLU_DEVICE", "auto"))
    ap.add_argument("--model-dir", default=os.environ.get("NLU_MODEL_DIR") or "out/onnx")
    ap.add_argument("--now", help='the "now" of the time parser, ISO format, in America/Sao_Paulo (default: the current time)')
    ap.add_argument("--json", action="store_true", help="print the result as JSON")
    ap.add_argument("--verbose", action="store_true", help="show the runtime logs (a device that fails, a model that loads)")
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO if a.verbose else logging.CRITICAL, format="%(levelname)s %(name)s: %(message)s")
    if not os.path.exists(os.path.join(a.model_dir, "joint.int8.onnx")) and not os.path.exists(os.path.join(a.model_dir, "joint.onnx")):
        print(f"no model in {a.model_dir}: run make train-joint export-joint, or set NLU_MODEL_DIR / --model-dir", file=sys.stderr)
        return 1
    rt = Runtime(a.model_dir, a.device, 4)
    time_rt = TimeRuntime(a.model_dir, 2)
    now = datetime.now(TZ)
    if a.now:
        given = datetime.fromisoformat(a.now)
        now = given.replace(tzinfo=TZ) if given.tzinfo is None else given.astimezone(TZ)

    def one(text: str) -> None:
        try:
            r = classify(text, rt)
        except ModelUnavailable as e:
            print(f"the model cannot run: {e}", file=sys.stderr)
            return
        d = result_dict(text, r, now, time_rt)
        print(json.dumps(d, ensure_ascii=False) if a.json else show(d), flush=True)

    if a.text:
        one(" ".join(a.text))
        return 0
    interactive = sys.stdin.isatty()
    if interactive:
        print("type a sentence (an empty line or Ctrl-D ends)", file=sys.stderr)
    while True:
        try:
            line = input("> " if interactive else "")
        except (EOFError, KeyboardInterrupt):
            break
        if not line.strip():
            if interactive:
                break
            continue
        one(line.strip())
    return 0


if __name__ == "__main__":
    sys.exit(main())
