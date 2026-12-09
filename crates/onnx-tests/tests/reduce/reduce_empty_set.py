#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/reduce/reduce_empty_set.onnx
#
# ReduceMax, ReduceMin and ReduceLogSumExp over a zero-sized axis. ONNX defines
# the result over an empty set as the reduction's identity: the lowest value of
# the type for Max, the highest for Min, and -inf for LogSumExp.

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 0, 4])
xi = helper.make_tensor_value_info("xi", TensorProto.INT32, [2, 0, 4])
outputs = [
    helper.make_tensor_value_info("max_out", TensorProto.FLOAT, [2, 1, 4]),
    helper.make_tensor_value_info("min_out", TensorProto.FLOAT, [2, 1, 4]),
    helper.make_tensor_value_info("lse_out", TensorProto.FLOAT, [2, 4]),
    helper.make_tensor_value_info("max_int_out", TensorProto.INT32, [2, 4]),
    helper.make_tensor_value_info("min_int_out", TensorProto.INT32, [2, 4]),
]
axes = numpy_helper.from_array(np.array([1], dtype=np.int64), "axes")

nodes = [
    helper.make_node("ReduceMax", ["x", "axes"], ["max_out"], keepdims=1),
    helper.make_node("ReduceMin", ["x", "axes"], ["min_out"], keepdims=1),
    helper.make_node("ReduceLogSumExp", ["x", "axes"], ["lse_out"], keepdims=0),
    helper.make_node("ReduceMax", ["xi", "axes"], ["max_int_out"], keepdims=0),
    helper.make_node("ReduceMin", ["xi", "axes"], ["min_int_out"], keepdims=0),
]

graph = helper.make_graph(nodes, "reduce_empty_set", [x, xi], outputs, initializer=[axes])
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
onnx.checker.check_model(model)
onnx.save(model, Path(__file__).with_name("reduce_empty_set.onnx"))

feeds = {
    "x": np.zeros((2, 0, 4), dtype=np.float32),
    "xi": np.zeros((2, 0, 4), dtype=np.int32),
}
for name, value in zip(
    [o.name for o in outputs], ReferenceEvaluator(model).run(None, feeds)
):
    print(f"{name}: {value.dtype} {value.shape} {value.tolist()}")
