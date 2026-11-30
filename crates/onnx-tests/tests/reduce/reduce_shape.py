#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/reduce/reduce_shape.onnx
# Reductions whose input is a Shape rather than a tensor, as PyTorch emits when a
# model computes an element count: Shape -> Gather -> ReduceProd -> Cast.

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def main() -> None:
    idx = numpy_helper.from_array(np.array([0, 2], dtype=np.int64), "idx")
    axes = numpy_helper.from_array(np.array([0], dtype=np.int64), "axes")

    nodes = [
        helper.make_node("Shape", ["x"], ["shp"]),
        helper.make_node("Gather", ["shp", "idx"], ["dims"], axis=0),
        helper.make_node("ReduceProd", ["dims"], ["prod_i64"], keepdims=0),
        helper.make_node("Cast", ["prod_i64"], ["prod"], to=TensorProto.FLOAT),
        helper.make_node("ReduceMax", ["shp"], ["max_dim"], keepdims=0),
        helper.make_node("ReduceMin", ["shp", "axes"], ["min_dim"], keepdims=0),
        helper.make_node("ReduceSum", ["shp"], ["sum_dims"], keepdims=1),
    ]

    graph = helper.make_graph(
        nodes,
        "reduce_shape",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["B", 3, 4])],
        [
            helper.make_tensor_value_info("prod", TensorProto.FLOAT, []),
            helper.make_tensor_value_info("max_dim", TensorProto.INT64, []),
            helper.make_tensor_value_info("min_dim", TensorProto.INT64, []),
            helper.make_tensor_value_info("sum_dims", TensorProto.INT64, [1]),
        ],
        initializer=[idx, axes],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 19)])
    model.ir_version = 8
    onnx.checker.check_model(model)

    x = np.zeros([5, 3, 4], dtype=np.float32)
    names = ["prod", "max_dim", "min_dim", "sum_dims"]
    for name, value in zip(names, ReferenceEvaluator(model).run(None, {"x": x})):
        print(f"{name}: {value.tolist()}")

    onnx.save(model, Path(__file__).with_name("reduce_shape.onnx"))
    print("Generated reduce_shape.onnx")


if __name__ == "__main__":
    main()
