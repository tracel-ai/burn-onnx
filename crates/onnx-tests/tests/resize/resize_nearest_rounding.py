#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
#   "onnxruntime",
# ]
# ///

# used to generate model: resize_nearest_rounding.onnx
#
# Nearest Resize with the default attributes (half_pixel, round_prefer_floor), which burn's
# interpolate has no mode for: constant sizes, constant scales that do not divide the input,
# and runtime sizes with keep_aspect_ratio_policy, where the coordinates follow the common
# scale and not output size / input size.

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper, numpy_helper


def main():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 1, 5, 4])
    sizes = helper.make_tensor_value_info("sizes", TensorProto.INT64, [2])
    outputs = [
        helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1, None, None])
        for name in ("y_sizes", "y_scales", "y_not_larger")
    ]
    initializers = [
        numpy_helper.from_array(np.array([1, 1, 2, 3], dtype=np.int64), name="const_sizes"),
        numpy_helper.from_array(np.array([1.0, 1.0, 0.7, 1.5], dtype=np.float32), name="const_scales"),
    ]
    nodes = [
        helper.make_node("Resize", ["x", "", "", "const_sizes"], ["y_sizes"], mode="nearest"),
        helper.make_node("Resize", ["x", "", "const_scales"], ["y_scales"], mode="nearest"),
        helper.make_node(
            "Resize",
            ["x", "", "", "sizes"],
            ["y_not_larger"],
            mode="nearest",
            axes=[2, 3],
            keep_aspect_ratio_policy="not_larger",
        ),
    ]
    graph = helper.make_graph(nodes, "resize_nearest_rounding_graph", [x, sizes], outputs, initializers)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, "resize_nearest_rounding.onnx")

    session = ort.InferenceSession(model.SerializeToString(), providers=["CPUExecutionProvider"])
    data = np.arange(20, dtype=np.float32).reshape(1, 1, 5, 4)
    # not_larger: scale 2 / 5 = 0.4, output 2x2
    for out in session.run(None, {"x": data, "sizes": np.array([2, 4], dtype=np.int64)}):
        print(out.shape, out.tolist())


if __name__ == "__main__":
    main()
