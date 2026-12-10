#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: max_variadic.onnx
# Max with one input (identity) and with three inputs of different ranks (broadcast).

import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator
import numpy as np


def build_model():
    nodes = [
        helper.make_node("Max", ["a"], ["one"], name="/MaxOne"),
        helper.make_node("Max", ["a", "b", "c"], ["three"], name="/MaxThree"),
    ]
    inputs = [
        helper.make_tensor_value_info("a", TensorProto.FLOAT, [3]),
        helper.make_tensor_value_info("b", TensorProto.FLOAT, [2, 3]),
        helper.make_tensor_value_info("c", TensorProto.FLOAT, [2, 1, 3]),
    ]
    outputs = [
        helper.make_tensor_value_info("one", TensorProto.FLOAT, [3]),
        helper.make_tensor_value_info("three", TensorProto.FLOAT, [2, 2, 3]),
    ]
    graph = helper.make_graph(nodes, "main_graph", inputs, outputs)
    return helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_operatorsetid("", 13)]
    )


def main():
    model = build_model()
    file_name = "max_variadic.onnx"
    onnx.checker.check_model(model)
    onnx.save(model, file_name)
    print(f"Finished exporting model to {file_name}")

    a = np.array([1.0, 5.0, -2.0], dtype=np.float32)
    b = np.array([[0.0, 6.0, -3.0], [2.0, 4.0, -1.0]], dtype=np.float32)
    c = np.array([[[3.0, 0.0, -2.5]], [[-1.0, 7.0, 0.5]]], dtype=np.float32)
    one, three = ReferenceEvaluator(model).run(None, {"a": a, "b": b, "c": c})
    print(f"one: {one.tolist()}")
    print(f"three: {three.tolist()}")


if __name__ == "__main__":
    main()
