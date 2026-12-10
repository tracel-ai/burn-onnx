#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: where_shape_cond_tensor.onnx
#
# The condition compares two shapes, so it is a Shape in the IR, while x and y
# are tensors. Covers operands of rank 1 and of rank 2 (broadcast condition).

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


def main():
    inputs = [
        helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3, 4]),
        helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 5, 4]),
        helper.make_tensor_value_info("x1", TensorProto.INT64, [3]),
        helper.make_tensor_value_info("y1", TensorProto.INT64, [3]),
        helper.make_tensor_value_info("x2", TensorProto.FLOAT, [2, 3]),
        helper.make_tensor_value_info("y2", TensorProto.FLOAT, [2, 3]),
    ]
    outputs = [
        helper.make_tensor_value_info("out1", TensorProto.INT64, [3]),
        helper.make_tensor_value_info("out2", TensorProto.FLOAT, [2, 3]),
    ]
    nodes = [
        helper.make_node("Shape", ["a"], ["shape_a"]),
        helper.make_node("Shape", ["b"], ["shape_b"]),
        helper.make_node("Equal", ["shape_a", "shape_b"], ["cond"]),
        helper.make_node("Where", ["cond", "x1", "y1"], ["out1"]),
        helper.make_node("Where", ["cond", "x2", "y2"], ["out2"]),
    ]
    graph = helper.make_graph(nodes, "where_shape_cond_tensor", inputs, outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).with_name("where_shape_cond_tensor.onnx"))

    out1, out2 = ReferenceEvaluator(model).run(
        None,
        {
            "a": np.zeros((2, 3, 4), dtype=np.float32),
            "b": np.zeros((2, 5, 4), dtype=np.float32),
            "x1": np.array([1, 2, 3], dtype=np.int64),
            "y1": np.array([10, 20, 30], dtype=np.int64),
            "x2": np.array([[1, 2, 3], [4, 5, 6]], dtype=np.float32),
            "y2": np.array([[10, 20, 30], [40, 50, 60]], dtype=np.float32),
        },
    )
    print("out1:", out1.tolist())
    print("out2:", out2.tolist())


if __name__ == "__main__":
    main()
