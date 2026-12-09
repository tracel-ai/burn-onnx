#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# BatchNormalization without epsilon/momentum attributes, so the ONNX defaults
# (epsilon=1e-5) apply. One channel has zero variance, which makes epsilon
# observable in the output.

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def main():
    scale = numpy_helper.from_array(np.array([1.0, 2.0, 0.5], dtype=np.float32), "scale")
    bias = numpy_helper.from_array(np.array([0.0, 1.0, -1.0], dtype=np.float32), "bias")
    mean = numpy_helper.from_array(np.array([0.0, 0.5, -0.5], dtype=np.float32), "mean")
    var = numpy_helper.from_array(np.array([0.0, 1.0, 0.25], dtype=np.float32), "var")

    node = helper.make_node(
        "BatchNormalization", ["x", "scale", "bias", "mean", "var"], ["y"]
    )
    graph = helper.make_graph(
        [node],
        "batch_norm_default_epsilon",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 3, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 3, 2])],
        initializer=[scale, bias, mean, var],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    onnx.checker.check_model(model)
    onnx.save(model, "batch_norm_default_epsilon.onnx")

    x = np.array([[[0.01, -0.02], [1.5, 0.5], [0.0, -1.0]]], dtype=np.float32)
    (y,) = ReferenceEvaluator(model).run(None, {"x": x})
    print("Input:", x.tolist())
    print("Output:", y.tolist())


if __name__ == "__main__":
    main()
