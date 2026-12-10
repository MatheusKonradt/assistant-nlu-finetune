"""Shared fixtures. Tests marked `model` need the exported model files (out/onnx)."""

import os
import pathlib

import pytest

ROOT = pathlib.Path(__file__).resolve().parents[1]
MODEL_DIR = pathlib.Path(os.environ.get("NLU_MODEL_DIR") or ROOT / "out" / "onnx")


def pytest_collection_modifyitems(config, items):
    no_model = not (MODEL_DIR / "joint.int8.onnx").exists()
    for item in items:
        if "model" in item.keywords and no_model:
            item.add_marker(pytest.mark.skip(reason=f"no model files in {MODEL_DIR} (make train-joint export-joint)"))


@pytest.fixture(scope="session")
def cpu_runtime():
    from nlu.joint.runtime import Runtime

    return Runtime(str(MODEL_DIR), "cpu", 4)
