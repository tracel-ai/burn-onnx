#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/pad/pad_bool.onnx
# Pads a boolean mask three times: with a constant `true` initializer, with a
# boolean constant_value supplied as a graph input, and with one computed by
# another node.

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def main() -> None:
    pad_token = numpy_helper.from_array(np.array(256, dtype=np.int32), "pad_token")
    pads = numpy_helper.from_array(np.array([0, 1, 0, 2], dtype=np.int64), "pads")
    true_val = numpy_helper.from_array(np.array(True), "true_val")

    nodes = [
        helper.make_node("Equal", ["x", "pad_token"], ["mask"]),
        helper.make_node(
            "Pad", ["mask", "pads", "true_val"], ["padded_true"], mode="constant"
        ),
        helper.make_node("Pad", ["mask", "pads", "fill"], ["padded_fill"], mode="constant"),
        helper.make_node("ReduceMax", ["mask"], ["any_pad"], keepdims=0),
        helper.make_node("Pad", ["mask", "pads", "any_pad"], ["padded_any"], mode="constant"),
    ]

    graph = helper.make_graph(
        nodes,
        "pad_bool",
        [
            helper.make_tensor_value_info("x", TensorProto.INT32, [2, 3]),
            helper.make_tensor_value_info("fill", TensorProto.BOOL, []),
        ],
        [
            helper.make_tensor_value_info("padded_true", TensorProto.BOOL, [2, 6]),
            helper.make_tensor_value_info("padded_fill", TensorProto.BOOL, [2, 6]),
            helper.make_tensor_value_info("padded_any", TensorProto.BOOL, [2, 6]),
        ],
        initializer=[pad_token, pads, true_val],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    x = np.array([[7, 256, 9], [256, 256, 3]], dtype=np.int32)
    padded_true, padded_fill, padded_any = ReferenceEvaluator(model).run(
        None, {"x": x, "fill": np.array(False)}
    )
    print("padded_true:", padded_true.tolist())
    print("padded_fill (fill=False):", padded_fill.tolist())
    print("padded_any:", padded_any.tolist())

    onnx.save(model, Path(__file__).with_name("pad_bool.onnx"))
    print("Generated pad_bool.onnx")


if __name__ == "__main__":
    main()
