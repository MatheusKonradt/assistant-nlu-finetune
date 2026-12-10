"""The joint model and its devices.

One ONNX model with three outputs (intent, slots, split). Devices, in order: the Intel GPU (OpenVINO, `joint.onnx`, 32-bit), then the
CPU (onnxruntime, `joint.int8.onnx`, 8-bit). A device that fails is skipped for FAILURE_S seconds. The runtime looks at the model files
every RELOAD_S seconds and loads a changed file again, with no restart. No network is used here.

Settings (env): NLU_MODEL_DIR, NLU_DEVICE (auto, gpu, cpu), NLU_THREADS (CPU threads).
"""

import logging
import os
import threading
import time
from dataclasses import dataclass, field
from typing import Callable, Protocol

import numpy as np

log = logging.getLogger("nlu.runtime")

ENGINE = "bert-joint-1"  # written in chat.slots.engine
FAILURE_S = 60.0  # after a failure, a device is not tried again for this long
RELOAD_S = 30.0  # how often the files are checked
FILES = {"gpu": "joint.onnx", "cpu": "joint.int8.onnx"}
DEVICES = ["gpu", "cpu"]
GPU_NODE = "/dev/dri/renderD128"


class ModelUnavailable(Exception):
    """No device can run the model: no file, no usable device, or every device failed."""


class Session(Protocol):
    def run(self, ids: list[int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The scores of one input: intent (6,), slots (pieces, 13), split (pieces, 2)."""

    def release(self) -> None: ...


@dataclass
class RunOut:
    intent: np.ndarray
    slots: np.ndarray
    split: np.ndarray
    device: str
    failures: list[dict] = field(default_factory=list)  # devices that failed in this call: {device, error} (never the text)


def _inputs(ids: list[int]) -> dict[str, np.ndarray]:
    n = len(ids)
    return {
        "input_ids": np.array([ids], dtype=np.int64),
        "attention_mask": np.ones((1, n), dtype=np.int64),
        "token_type_ids": np.zeros((1, n), dtype=np.int64),
    }


class CpuSession:
    """onnxruntime on the CPU, with the 8-bit file."""

    def __init__(self, path: str, threads: int):
        import onnxruntime as ort

        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        # No memory arena and no memory pattern: less RAM for a small cost per command (`make bench` shows both).
        opts.enable_cpu_mem_arena = False
        opts.enable_mem_pattern = False
        self._sess = ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])

    def run(self, ids):
        intent, slots, split = self._sess.run(["intent", "slots", "split"], _inputs(ids))
        return intent[0], slots[0], split[0]

    def release(self):
        self._sess = None


class OpenvinoSession:
    """OpenVINO with the 32-bit file. `device` is GPU in production; CPU runs the same path on a machine with no Intel GPU (tests)."""

    def __init__(self, path: str, device: str = "GPU"):
        import openvino as ov

        core = ov.Core()
        if not any(d == device or d.startswith(device + ".") for d in core.available_devices):
            raise RuntimeError(f"OpenVINO has no {device} device")
        self._compiled = core.compile_model(core.read_model(path), device)
        self._request = self._compiled.create_infer_request()

    def run(self, ids):
        # One infer request: the runtime calls this under its device lock.
        self._request.infer(_inputs(ids))
        get = lambda name: np.array(self._request.get_tensor(self._compiled.output(name)).data, copy=True)  # copies: the next run reuses the memory
        return get("intent")[0], get("slots")[0], get("split")[0]

    def release(self):
        self._request = None
        self._compiled = None


class Runtime:
    def __init__(
        self,
        model_dir: str,
        device: str = "auto",
        threads: int = 2,
        *,
        clock: Callable[[], float] = time.monotonic,
        loader: Callable[[str, str], Session] | None = None,
        gpu_node: str = GPU_NODE,
        openvino_device: str = "GPU",
    ):
        self.model_dir, self.threads, self.clock = model_dir, max(1, threads), clock
        self.wanted = ["gpu"] if device == "gpu" else ["cpu"] if device == "cpu" else list(DEVICES)
        self._loader, self._gpu_node, self._ov_device = loader, gpu_node, openvino_device
        self._failed_at: dict[str, float] = {}
        self._sessions: dict[str, Session] = {}
        self._checked_at = -1e9
        self._present: dict[str, bool] = {d: False for d in DEVICES}
        self._sig: dict[str, tuple | None] = {}
        self._locks = {d: threading.Lock() for d in DEVICES}  # one run at a time per device (the GPU is not shared by two runs)
        self._retired: dict[str, list[Session]] = {}  # sessions of a replaced file, still in use by a run: released when the run is over
        self._loaded_sig: dict[str, tuple | None] = {}  # the file signature that each loaded session was made from
        self._meta = threading.Lock()

    @classmethod
    def from_env(cls, env=os.environ) -> "Runtime":
        try:
            threads = int(env.get("NLU_THREADS", "2"))
        except ValueError:
            threads = 2
        return cls(env.get("NLU_MODEL_DIR", "/models"), env.get("NLU_DEVICE", "auto"), threads)

    # --- files -------------------------------------------------------------------------------------------------------
    def _path(self, device: str) -> str:
        return os.path.join(self.model_dir, FILES[device])

    def _scan(self) -> tuple[dict[str, bool], dict[str, tuple | None]]:
        present, sig = {}, {}
        for d in DEVICES:
            sig[d] = self._sig_of(d)
            present[d] = sig[d] is not None and sig[d][0] > 0 and (d == "cpu" or os.path.exists(self._gpu_node))  # the GPU needs its device node too
        return present, sig

    def _refresh(self, now: float) -> list[str]:
        """The devices that can run now: allowed, with their file, and not failed in the last FAILURE_S. Drops the session of a changed file."""
        with self._meta:
            if now - self._checked_at >= RELOAD_S:
                present, sig = self._scan()
                for d in DEVICES:
                    if self._sig.get(d) is not None and sig[d] != self._sig[d]:
                        self._failed_at.pop(d, None)  # a new file gets a fresh chance: the old one may be why the device failed
                self._present, self._sig, self._checked_at = present, sig, now
                for d in [d for d in self._sessions if sig[d] != self._loaded_sig.get(d)]:
                    self._retire(d)  # the session in memory was made from another file: it has the old model
                self._flush_retired()
            return [d for d in self.wanted if self._present[d] and now - self._failed_at.get(d, -1e9) >= FAILURE_S]

    def _drop(self, device: str) -> None:
        """Release the session of a device that just failed (the caller holds the device lock: no other run uses it)."""
        s = self._sessions.pop(device, None)
        if s is not None:
            self._release(s)

    def _retire(self, device: str) -> None:
        """Take the session of a replaced file out of use. A run that is using it keeps it until it ends (`_release_retired`)."""
        s = self._sessions.pop(device, None)
        if s is None:
            return
        if self._locks[device].acquire(blocking=False):  # no run is using the device
            try:
                self._release(s)
            finally:
                self._locks[device].release()
        else:
            self._retired.setdefault(device, []).append(s)  # `_flush_retired` or the run releases it

    def _flush_retired(self) -> None:
        """Release the retired sessions of the devices that no run is using now (a run releases its own when it ends)."""
        for device in list(self._retired):
            if self._locks[device].acquire(blocking=False):
                try:
                    old = self._retired.pop(device, [])
                    for s in old:
                        self._release(s)
                finally:
                    self._locks[device].release()

    def _release_retired(self, device: str) -> None:
        """Called by a run that holds the device lock, after it ended."""
        with self._meta:
            old = self._retired.pop(device, [])
        for s in old:
            self._release(s)

    @staticmethod
    def _release(s: Session) -> None:
        try:
            s.release()
        except Exception:  # a session that fails to release has nothing more to free
            pass

    def usable(self) -> list[str]:
        return self._refresh(self.clock())

    def mark_failed(self, device: str) -> None:
        with self._meta:
            self._failed_at[device] = self.clock()
            self._drop(device)

    # --- run ---------------------------------------------------------------------------------------------------------
    def _sig_of(self, device: str) -> tuple | None:
        try:
            st = os.stat(self._path(device))
            return (st.st_size, st.st_mtime_ns)
        except OSError:
            return None

    def _load(self, device: str) -> Session:
        if self._loader is not None:
            return self._loader(device, self._path(device))
        if device == "gpu":
            return OpenvinoSession(self._path(device), self._ov_device)
        return CpuSession(self._path(device), self.threads)

    def _session(self, device: str) -> Session:
        s = self._sessions.get(device)
        if s is None:
            sig = self._sig_of(device)
            s = self._load(device)
            if self._sig_of(device) != sig:  # the file was replaced while it loaded: this session has the old model
                self._release(s)
                sig = self._sig_of(device)
                s = self._load(device)
            self._sessions[device] = s
            self._loaded_sig[device] = sig
        return s

    def run(self, ids: list[int]) -> RunOut:
        """Run the model on the word pieces of one input. A device that raises is marked as failed and the next one is tried with the
        same input. Raises ModelUnavailable when no device can run it."""
        failures: list[dict] = []
        for device in self._refresh(self.clock()):
            with self._locks[device]:
                if self.clock() - self._failed_at.get(device, -1e9) < FAILURE_S:
                    continue  # it failed while this call waited for the lock: the first caller reported it
                try:
                    intent, slots, split = self._session(device).run(ids)
                    return RunOut(np.asarray(intent), np.asarray(slots), np.asarray(split), device, failures)
                except Exception as e:  # any failure of a device sends the run to the next one
                    failures.append({"device": device, "error": f"{type(e).__name__}: {e}"})
                    log.error("the %s device failed (%s: %s); it is not tried again for %d s", device, type(e).__name__, e, FAILURE_S)
                    self.mark_failed(device)
                finally:
                    self._release_retired(device)
        detail = "; ".join(f"{f['device']}: {f['error']}" for f in failures)
        raise ModelUnavailable("no device could run the model" + (f" ({detail})" if detail else " (no model file loaded)"))

    def status(self) -> dict:
        """For /healthz: ok when some device can run."""
        devices = self.usable()
        if devices:
            return {"status": "ok", "device": devices[0]}
        return {"status": "unavailable", "reason": "no model file is loaded" if not any(self._present.values()) else "every device failed; retrying"}
