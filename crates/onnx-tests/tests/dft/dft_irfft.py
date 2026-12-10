#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# used to generate model: dft_irfft.onnx
#
# Inverse one-sided DFT (IRFFT): a one-sided complex spectrum gives a real
# signal. Covers the default length 2 * (bins - 1), an odd dft_length, which
# zero-pads the spectrum, and one that truncates it. The input is named `re`,
# like a temporary of the generated code.

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def main():
    x = helper.make_tensor_value_info("re", TensorProto.FLOAT, [1, 4, 2])
    outputs = [
        helper.make_tensor_value_info("default_len", TensorProto.FLOAT, [1, 6, 1]),
        helper.make_tensor_value_info("padded", TensorProto.FLOAT, [1, 9, 1]),
        helper.make_tensor_value_info("truncated", TensorProto.FLOAT, [1, 4, 1]),
    ]
    initializers = [
        numpy_helper.from_array(np.array(v, dtype=np.int64), name=n)
        for n, v in [("len9", 9), ("len4", 4), ("axis", 1)]
    ]
    attrs = dict(inverse=1, onesided=1)
    nodes = [
        helper.make_node("DFT", ["re", "", "axis"], ["default_len"], **attrs),
        helper.make_node("DFT", ["re", "len9", "axis"], ["padded"], **attrs),
        helper.make_node("DFT", ["re", "len4", "axis"], ["truncated"], **attrs),
    ]
    graph = helper.make_graph(nodes, "dft_irfft", [x], outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 20)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).with_name("dft_irfft.onnx"))

    data = np.array([[[3, 0], [-1, 2], [0.5, -1.5], [2, 0]]], dtype=np.float32)
    for output, value in zip(outputs, ReferenceEvaluator(model).run(None, {"re": data})):
        print(f"{output.name}: {value.shape} {np.round(value, 6).flatten().tolist()}")


if __name__ == "__main__":
    main()
