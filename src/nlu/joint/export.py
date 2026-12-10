"""Export the trained joint model to ONNX: `joint.onnx` (32-bit, for the Intel GPU) and `joint.int8.onnx` (8-bit, for the CPU).

    uv run --group train python -m nlu.joint.export     # reads out/joint, writes out/onnx

The tokenizer is not in the ONNX file: the pipeline has its own (nlu.shared.tokenizer, with the committed tokenizer.json).
`torch.onnx.export` gets the inputs by position: a wrong order does not fail, the model runs and gives wrong answers.
"""

import os

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import AutoTokenizer

from nlu.joint.train import ONNX, OUT, Joint


def export():
    os.makedirs(ONNX, exist_ok=True)
    model = Joint.from_pretrained(OUT).eval()
    tok = AutoTokenizer.from_pretrained(OUT)

    class ForExport(nn.Module):  # the three outputs as a tuple; the model is a submodule, so its weights are weights and not constants
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            o = self.model(input_ids, attention_mask, token_type_ids)
            return o["intent"], o["slots"], o["split"]

    enc = tok([["adicione", "massa", "na", "lista"], ["oi"]], is_split_into_words=True, padding=True, return_tensors="pt")
    inputs = ["input_ids", "attention_mask", "token_type_ids"]  # the order of forward(): the export passes the inputs by position
    axes = {n: {0: "batch", 1: "seq"} for n in inputs} | {"intent": {0: "batch"}, "slots": {0: "batch", 1: "seq"}, "split": {0: "batch", 1: "seq"}}
    path = f"{ONNX}/joint.onnx"
    torch.onnx.export(ForExport(), tuple(enc[n] for n in inputs), path, input_names=inputs, output_names=["intent", "slots", "split"], dynamic_axes=axes, opset_version=17, dynamo=False)
    quantize_dynamic(path, f"{ONNX}/joint.int8.onnx", weight_type=QuantType.QInt8)
    for f in ("joint.onnx", "joint.int8.onnx"):
        print(f, f"{os.path.getsize(f'{ONNX}/{f}') / 1e6:.0f} MB")


if __name__ == "__main__":
    export()
