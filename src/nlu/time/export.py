"""Export the trained tagger to ONNX: `time.int8.onnx` (8 bits, for the CPU). The 32-bit file stays in out/time and is not pushed.

    uv run --group train python -m nlu.time.export     # reads out/time, writes out/onnx/time.int8.onnx

The tokenizer is not in the ONNX file: the pipeline has its own (nlu.shared.tokenizer). `torch.onnx.export` gets the inputs by position.
"""

import os

import torch
from onnxruntime.quantization import QuantType, quantize_dynamic
from torch import nn
from transformers import AutoTokenizer

from nlu.time.train import OUT, Tagger

ONNX = "out/onnx"


def export():
    os.makedirs(ONNX, exist_ok=True)
    model = Tagger.from_pretrained(OUT).eval()
    tok = AutoTokenizer.from_pretrained(OUT)

    class ForExport(nn.Module):
        def __init__(self):
            super().__init__()
            self.model = model

        def forward(self, input_ids, attention_mask, token_type_ids):
            return self.model(input_ids, attention_mask, token_type_ids)["tags"]

    enc = tok([["amanhã", "às", "9"], ["em", "5", "horas"]], is_split_into_words=True, padding=True, return_tensors="pt")
    inputs = ["input_ids", "attention_mask", "token_type_ids"]
    axes = {n: {0: "batch", 1: "seq"} for n in inputs} | {"tags": {0: "batch", 1: "seq"}}
    full = f"{OUT}/time.onnx"
    torch.onnx.export(ForExport(), tuple(enc[n] for n in inputs), full, input_names=inputs, output_names=["tags"], dynamic_axes=axes, opset_version=17, dynamo=False)
    quantize_dynamic(full, f"{ONNX}/time.int8.onnx", weight_type=QuantType.QInt8)
    print("time.int8.onnx", f"{os.path.getsize(f'{ONNX}/time.int8.onnx') / 1e6:.0f} MB")


if __name__ == "__main__":
    export()
