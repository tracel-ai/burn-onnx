#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/sum/sum_mean_broadcast.onnx
#
# Sum and Mean whose inputs have different ranks: a scalar constant first (as in
# the expanded Gelu function body), a rank-2 tensor, a rank-1 tensor and a
# scalar graph input.

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

a = helper.make_tensor_value_info("a", TensorProto.FLOAT, [2, 3])
b = helper.make_tensor_value_info("b", TensorProto.FLOAT, [3])
s = helper.make_tensor_value_info("s", TensorProto.FLOAT, [])
sum_out = helper.make_tensor_value_info("sum_out", TensorProto.FLOAT, [2, 3])
mean_out = helper.make_tensor_value_info("mean_out", TensorProto.FLOAT, [2, 3])

nodes = [
    helper.make_node(
        "Constant",
        [],
        ["c"],
        value=numpy_helper.from_array(np.array(0.5, dtype=np.float32), "c"),
    ),
    helper.make_node("Sum", ["c", "a", "b", "s"], ["sum_out"]),
    # ReferenceEvaluator's Mean accumulates in place into its first input, so that
    # one has to carry the full output shape.
    helper.make_node("Mean", ["a", "c", "b", "s"], ["mean_out"]),
]

graph = helper.make_graph(nodes, "sum_mean_broadcast", [a, b, s], [sum_out, mean_out])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, "sum_mean_broadcast.onnx")

a_val = np.array([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]], dtype=np.float32)
b_val = np.array([10.0, 20.0, 30.0], dtype=np.float32)
s_val = np.array(2.0, dtype=np.float32)
sum_val, mean_val = ReferenceEvaluator(model).run(None, {"a": a_val, "b": b_val, "s": s_val})
print("sum:", sum_val.tolist())
print("mean:", mean_val.tolist())
