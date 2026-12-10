"""The tagger of the time parser: BERTimbau with one output layer, one role label for each word (spec time-parser FR-2, FR-10).

`time.int8.onnx` (8 bits, CPU only: a phrase is a few words, the GPU is not needed) is in the model folder, next to the joint model. The file is
checked every 30 s and loaded again when it changes, like the files of the joint model. A missing or broken file raises `ModelUnavailable`:
the chat stays pending and backbase retries it (CLAUDE.md: no second engine, no fallback).
"""

import logging
import os
import threading
import time
from datetime import datetime
from zoneinfo import ZoneInfo

import numpy as np

from nlu.runtime import ModelUnavailable
from nlu.timeparse.lexicon import LABELS
from nlu.timeparse.resolve import Parsed, resolve
from nlu.tokenizer import encode_words
from nlu.words import words

log = logging.getLogger("nlu.timeparse")

FILE = "time.int8.onnx"
CHECK_S = 30.0  # the file is looked at this often
MAX_CHARS = 100  # a time phrase is short
MAX_WORDS = 20


class TimeRuntime:
    """The session of the tagger. One run at a time. `tag(words)` gives one label for each word."""

    def __init__(self, model_dir: str, threads: int = 2, *, clock=time.monotonic):
        self.model_dir, self.threads, self.clock = model_dir, max(1, threads), clock
        self._lock = threading.Lock()
        self._sess = None
        self._sig: tuple | None = None
        self._checked = -1e9

    @classmethod
    def from_env(cls, env=os.environ) -> "TimeRuntime":
        try:
            threads = int(env.get("NLU_THREADS", "2"))
        except ValueError:
            threads = 2
        return cls(env.get("NLU_MODEL_DIR", "/models"), threads)

    @property
    def path(self) -> str:
        return os.path.join(self.model_dir, FILE)

    def _session(self):
        """The loaded session; the file is checked again every CHECK_S. Raises ModelUnavailable when there is no usable file."""
        now = self.clock()
        if self._sess is not None and now - self._checked < CHECK_S:
            return self._sess
        self._checked = now
        try:
            st = os.stat(self.path)
        except OSError:
            self._sess, self._sig = None, None
            raise ModelUnavailable(f"no {FILE} in the model folder") from None
        sig = (st.st_size, st.st_mtime_ns)
        if st.st_size == 0:
            raise ModelUnavailable(f"{FILE} is empty")
        if self._sess is None or sig != self._sig:
            try:
                import onnxruntime as ort

                opts = ort.SessionOptions()
                opts.intra_op_num_threads = self.threads
                opts.enable_cpu_mem_arena = False
                opts.enable_mem_pattern = False
                self._sess = ort.InferenceSession(self.path, opts, providers=["CPUExecutionProvider"])
            except Exception as e:  # a half-copied or wrong file: the type only, never a path with a secret
                self._sess, self._sig = None, None
                raise ModelUnavailable(f"{FILE} cannot be loaded ({type(e).__name__})") from None
            self._sig = sig
            log.info("the time model is loaded")
        return self._sess

    def tag(self, ws: list[str]) -> list[str]:
        with self._lock:
            sess = self._session()
            enc = encode_words(ws)
            n = len(enc.ids)
            feed = {"input_ids": np.array([enc.ids], dtype=np.int64), "attention_mask": np.ones((1, n), dtype=np.int64), "token_type_ids": np.zeros((1, n), dtype=np.int64)}
            try:
                scores = sess.run(["tags"], feed)[0][0]
            except Exception as e:
                self._sess = None
                raise ModelUnavailable(f"the time model failed ({type(e).__name__})") from None
        out = ["O"] * len(ws)
        seen: set[int] = set()
        for pos, owner in enumerate(enc.word_map):
            if owner is not None and owner not in seen:  # the first piece of a word decides its label
                seen.add(owner)
                out[owner] = LABELS[int(np.argmax(scores[pos]))]
        return out


_default: TimeRuntime | None = None


def default_runtime() -> TimeRuntime:
    """The runtime of the process, from the environment."""
    global _default
    if _default is None:
        _default = TimeRuntime.from_env()
    return _default


def parse(text: str, now: datetime, tz: str = "America/Sao_Paulo", runtime: TimeRuntime | None = None) -> Parsed | None:
    """The time of a phrase, or None when it cannot be read. `now` is an aware datetime. Raises ModelUnavailable when the time model is missing.
    The text is never logged."""
    text = text.strip()
    if not text or len(text) > MAX_CHARS:
        return None
    ws = [w for w, _, _ in words(text)]
    if len(ws) > MAX_WORDS:
        return None
    labels = (runtime or default_runtime()).tag(ws)
    return resolve(ws, labels, now.astimezone(ZoneInfo(tz)))


__all__ = ["FILE", "TimeRuntime", "default_runtime", "parse"]
