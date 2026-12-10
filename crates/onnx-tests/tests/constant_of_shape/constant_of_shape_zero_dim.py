#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: constant_of_shape_zero_dim.onnx
# ConstantOfShape with a shape graph input that contains a zero dimension.

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


def create_model():
    shape_input = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
    output = helper.make_tensor_value_info("output", TensorProto.INT32, [None, None])
    node = helper.make_node(
        "ConstantOfShape",
        inputs=["shape"],
        outputs=["output"],
        value=helper.make_tensor("value", TensorProto.INT32, [1], [7]),
    )
    graph = helper.make_graph(
        [node], "constant_of_shape_zero_dim", [shape_input], [output]
    )
    return helper.make_model(graph, opset_imports=[helper.make_operatorsetid("", 16)])


if __name__ == "__main__":
    model = create_model()
    onnx.checker.check_model(model)
    onnx.save(model, "constant_of_shape_zero_dim.onnx")
    print("Created constant_of_shape_zero_dim.onnx")

    ref = ReferenceEvaluator(model)
    for shape in ([2, 0], [2, 3]):
        (out,) = ref.run(None, {"shape": np.array(shape, dtype=np.int64)})
        print(f"shape {shape}: dtype {out.dtype}, output shape {out.shape}, values {out.tolist()}")
