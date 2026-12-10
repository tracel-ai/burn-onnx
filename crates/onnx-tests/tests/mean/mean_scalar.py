#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/mean/mean_scalar.onnx
#
# Mean over scalar graph inputs only, in float and float16.

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator

F32, F16 = TensorProto.FLOAT, TensorProto.FLOAT16

graph = helper.make_graph(
    [
        helper.make_node("Mean", ["a", "b", "c"], ["mean_f32"]),
        helper.make_node("Mean", ["d", "e"], ["mean_f16"]),
    ],
    "mean_scalar",
    [helper.make_tensor_value_info(n, F32, []) for n in ("a", "b", "c")]
    + [helper.make_tensor_value_info(n, F16, []) for n in ("d", "e")],
    [
        helper.make_tensor_value_info("mean_f32", F32, []),
        helper.make_tensor_value_info("mean_f16", F16, []),
    ],
)
model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
onnx.checker.check_model(model)
onnx.save(model, "mean_scalar.onnx")

feeds = {n: np.array(v, dtype=np.float32) for n, v in {"a": 1.0, "b": 2.0, "c": 4.5}.items()}
feeds |= {n: np.array(v, dtype=np.float16) for n, v in {"d": 1.5, "e": 2.0}.items()}
print([float(v) for v in ReferenceEvaluator(model).run(None, feeds)])
