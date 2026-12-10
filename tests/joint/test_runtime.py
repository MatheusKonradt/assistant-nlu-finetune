"""The runtime of the model: devices, failures, reload (spec nlu-service S8 to S10). Fake sessions, a fake clock, files in a temp folder."""

import os

import numpy as np
import pytest

from nlu.joint.runtime import FAILURE_S, RELOAD_S, Runtime
from nlu.shared.errors import ModelUnavailable


class Clock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t

    def advance(self, s):
        self.t += s


class FakeSession:
    def __init__(self, device, fail):
        self.device, self.fail, self.released, self.calls = device, fail, False, 0

    def run(self, ids):
        self.calls += 1
        if self.fail:
            raise RuntimeError(f"{self.device} broke")
        n = len(ids)
        return np.zeros(6), np.zeros((n, 13)), np.zeros((n, 2))

    def release(self):
        self.released = True


class Env:
    """Model files in a temp folder, a fake clock, and a loader that records the sessions it made."""

    def __init__(self, tmp_path, gpu_fails=False, with_files=True):
        self.dir, self.clock, self.sessions, self.gpu_fails = tmp_path, Clock(), [], gpu_fails
        self.node = tmp_path / "renderD128"
        self.node.write_text("")
        if with_files:
            self.write("joint.onnx", "gpu-model")
            self.write("joint.int8.onnx", "cpu-model")

    def write(self, name, content):
        (self.dir / name).write_text(content)

    def loader(self, device, path):
        s = FakeSession(device, fail=self.gpu_fails and device == "gpu")
        self.sessions.append(s)
        return s

    def runtime(self, device="auto"):
        return Runtime(str(self.dir), device, 2, clock=self.clock, loader=self.loader, gpu_node=str(self.node))

    def made(self, device):
        return [s for s in self.sessions if s.device == device]


IDS = [101, 5000, 102]


def test_S8_a_device_that_fails_is_skipped_for_60_seconds(tmp_path):  # nlu-service S8 (FR-8)
    env = Env(tmp_path, gpu_fails=True)
    rt = env.runtime()
    first = rt.run(IDS)
    assert first.device == "cpu" and [f["device"] for f in first.failures] == ["gpu"]
    assert "RuntimeError" in first.failures[0]["error"]
    env.clock.advance(10)
    second = rt.run(IDS)
    assert second.device == "cpu" and second.failures == []
    assert env.made("gpu")[0].calls == 1 and len(env.made("gpu")) == 1  # not called again inside the window
    env.clock.advance(FAILURE_S)
    third = rt.run(IDS)
    assert third.device == "cpu" and [f["device"] for f in third.failures] == ["gpu"]
    assert len(env.made("gpu")) == 2  # a new session after the window


def test_S8_a_session_that_fails_to_load_is_a_failure_of_the_device(tmp_path):  # nlu-service S8 (FR-8)
    env = Env(tmp_path)

    def loader(device, path):
        if device == "gpu":
            raise OSError("no OpenCL")
        return env.loader(device, path)

    rt = Runtime(str(tmp_path), "auto", 2, clock=env.clock, loader=loader, gpu_node=str(env.node))
    out = rt.run(IDS)
    assert out.device == "cpu" and "OSError: no OpenCL" in out.failures[0]["error"]


def test_S8_the_gpu_needs_its_device_node_and_nlu_device_limits_the_devices(tmp_path):  # nlu-service S8 (FR-8)
    env = Env(tmp_path)
    os.remove(env.node)
    assert env.runtime().usable() == ["cpu"]  # the file is there, the device node is not
    env.node.write_text("")
    assert env.runtime().usable() == ["gpu", "cpu"]
    assert env.runtime("cpu").usable() == ["cpu"]
    assert env.runtime("gpu").usable() == ["gpu"]


def test_S8_every_device_failing_raises_model_unavailable(tmp_path):  # nlu-service S8 (FR-8)
    env = Env(tmp_path, gpu_fails=True)
    rt = env.runtime("gpu")
    with pytest.raises(ModelUnavailable, match="gpu: RuntimeError"):
        rt.run(IDS)
    with pytest.raises(ModelUnavailable):  # inside the window: no device is tried
        rt.run(IDS)
    assert len(env.made("gpu")) == 1


def test_S9_no_model_files_raises_model_unavailable(tmp_path):  # nlu-service S9 (FR-8)
    env = Env(tmp_path, with_files=False)
    rt = env.runtime()
    with pytest.raises(ModelUnavailable, match="no model file"):
        rt.run(IDS)
    assert rt.status()["status"] == "unavailable"
    assert env.sessions == []


def test_S10_a_changed_file_is_loaded_again_and_removed_files_stop_the_runs(tmp_path):  # nlu-service S10 (FR-8)
    env = Env(tmp_path)
    rt = env.runtime("cpu")
    rt.run(IDS)
    first = env.made("cpu")[0]
    env.write("joint.int8.onnx", "a new, longer cpu model")  # a new size
    rt.run(IDS)  # inside the check interval: the old session still runs
    assert len(env.made("cpu")) == 1
    env.clock.advance(RELOAD_S + 1)
    rt.run(IDS)
    assert len(env.made("cpu")) == 2 and first.released
    os.remove(tmp_path / "joint.int8.onnx")
    env.clock.advance(RELOAD_S + 1)
    with pytest.raises(ModelUnavailable):
        rt.run(IDS)
    assert rt.status()["status"] == "unavailable"
    env.write("joint.int8.onnx", "back again")
    env.clock.advance(RELOAD_S + 1)
    assert rt.run(IDS).device == "cpu"


def test_from_env_reads_the_settings():
    rt = Runtime.from_env({"NLU_MODEL_DIR": "/x", "NLU_DEVICE": "cpu", "NLU_THREADS": "abc"})
    assert rt.model_dir == "/x" and rt.wanted == ["cpu"] and rt.threads == 2
    assert Runtime.from_env({"NLU_THREADS": "3"}).threads == 3


# ---- review round 1 ----------------------------------------------------------------------------------------------------------------

class BlockingSession(FakeSession):
    """A session whose run waits for the test: a model push can arrive while a request is in flight."""

    def __init__(self, device, started, go):
        super().__init__(device, fail=False)
        self.started, self.go = started, go

    def run(self, ids):
        self.started.set()
        assert self.go.wait(5)
        if self.released:
            raise AttributeError("the session was released while a run used it")
        return super().run(ids)


def test_REV_nlu_service_r1_COR_1_a_reload_never_releases_a_session_that_a_run_is_using(tmp_path):  # [REV-nlu-service-r1-COR-1] nlu-service S10 (FR-8, section 8)
    import threading

    env = Env(tmp_path)
    started, go = threading.Event(), threading.Event()
    blocking = BlockingSession("cpu", started, go)
    sessions = [blocking]

    def loader(device, path):
        if sessions:
            return sessions.pop(0)
        return env.loader(device, path)

    rt = Runtime(str(tmp_path), "cpu", 2, clock=env.clock, loader=loader, gpu_node=str(env.node))
    out = {}
    t = threading.Thread(target=lambda: out.setdefault("r", _try(rt)))
    t.start()
    assert started.wait(5)
    env.write("joint.int8.onnx", "a new, longer cpu model")  # the push arrives while the run is in flight
    env.clock.advance(RELOAD_S + 1)
    try:
        rt.usable()  # the check that notices the new file
        assert not blocking.released, "released while a run was using it"
    finally:
        go.set()  # a failed assertion must not leave the worker waiting
        t.join(5)
    assert getattr(out["r"], "device", None) == "cpu", out["r"]
    assert blocking.released  # released after the run ended
    assert rt.run(IDS).device == "cpu" and len(env.made("cpu")) == 1  # the next run uses a new session


def _try(rt):
    try:
        return rt.run(IDS)
    except Exception as e:  # noqa: BLE001
        return e


def test_REV_nlu_service_r1_COR_1_a_session_loaded_from_the_old_file_is_not_kept(tmp_path):  # [REV-nlu-service-r1-COR-1] nlu-service S10 (FR-8)
    env = Env(tmp_path)
    made = []

    def loader(device, path):
        s = FakeSession(device, fail=False)
        made.append(s)
        if len(made) == 1:  # the file is replaced while the first session loads
            env.write("joint.int8.onnx", "the new and longer cpu model")
        return s

    rt = Runtime(str(tmp_path), "cpu", 2, clock=env.clock, loader=loader, gpu_node=str(env.node))
    rt.run(IDS)
    assert len(made) == 2 and made[0].released and not made[1].released  # the session of the old file was thrown away and loaded again


def test_REV_nlu_service_r1_COR_4_a_replaced_file_clears_the_failure_window(tmp_path):  # [REV-nlu-service-r1-COR-4] nlu-service S8, S10 (FR-8)
    env = Env(tmp_path, gpu_fails=True)
    rt = env.runtime("gpu")
    with pytest.raises(ModelUnavailable):
        rt.run(IDS)  # the old file is bad: the GPU is marked failed for 60 s
    env.gpu_fails = False
    env.write("joint.onnx", "a fixed model, longer than before")
    env.clock.advance(RELOAD_S + 1)  # past the file check, inside the failure window
    assert rt.run(IDS).device == "gpu"


def test_REV_nlu_service_r2_COR_6_a_retired_session_is_released_by_the_next_check_when_no_run_is_left(tmp_path):  # [REV-nlu-service-r2-COR-6] nlu-service S10 (FR-8)
    env = Env(tmp_path)
    rt = env.runtime("cpu")
    rt.run(IDS)
    old = env.made("cpu")[0]
    with rt._locks["cpu"]:  # a run holds the device while the file is replaced
        env.write("joint.int8.onnx", "a new, longer cpu model")
        env.clock.advance(RELOAD_S + 1)
        rt.usable()
        assert not old.released
    # the run ended without releasing it (it was interrupted, or the lock was taken just after its release step): nothing is using the device now
    env.clock.advance(RELOAD_S + 1)
    rt.usable()  # any later check (the health check runs every 10 s)
    assert old.released


def test_REV_nlu_service_r2_COR_6_a_session_whose_file_changed_after_it_loaded_is_retired(tmp_path):  # [REV-nlu-service-r2-COR-6] nlu-service S10 (FR-8)
    env = Env(tmp_path)
    rt = env.runtime("cpu")
    rt.run(IDS)
    old = env.made("cpu")[0]
    env.write("joint.int8.onnx", "a new, longer cpu model")
    rt._sig["cpu"] = rt._sig_of("cpu")  # a scan that already recorded the new signature (the narrow race: it dropped nothing, then the old session was stored)
    env.clock.advance(RELOAD_S + 1)
    rt.usable()
    assert old.released
    rt.run(IDS)
    assert len(env.made("cpu")) == 2
