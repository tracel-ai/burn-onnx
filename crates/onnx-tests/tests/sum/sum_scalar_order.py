#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/sum/sum_scalar_order.onnx
#
# Sum with scalar graph inputs before, between and after the tensors. The values
# cancel, so adding them in another order gives a different float32 result.

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

F32 = TensorProto.FLOAT
shapes = {"s": [], "t": [], "a": [2], "u": [], "b": [2]}

graph = helper.make_graph(
    [helper.make_node("Sum", list(shapes), ["output"])],
    "sum_scalar_order",
    [helper.make_tensor_value_info(n, F32, s) for n, s in shapes.items()],
    [helper.make_tensor_value_info("output", F32, [2])],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, "sum_scalar_order.onnx")

feeds = {"s": 1.0, "t": 1e8, "a": [-1e8, 0.0], "u": 3.0, "b": [1.0, -1e8]}
feeds = {n: np.array(v, dtype=np.float32) for n, v in feeds.items()}
print(ReferenceEvaluator(model).run(None, feeds)[0].tolist())
