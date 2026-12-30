#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "onnxruntime",
#   "numpy",
# ]
# ///

# used to generate model: resize_nearest_runtime_axes.onnx
#
# Resize (nearest, half_pixel, floor) with runtime sizes and omitted `axes`:
# - y_keep_aspect: keep_aspect_ratio_policy="not_smaller", sampling all axes including
#   batch/channel even when the output channel count stays equal to the input (e.g.
#   [1, 3, 10, 10] -> [1, 3, 11, 11] with common scale 1.1 maps channels [0, 1, 2] -> [0, 0, 1]).
# - y_stretch: stretch policy on all axes, covering batch/channel resizing and shrinking
#   an axis before expanding another without allocating a huge intermediate tensor.
# Expected values from ONNX Runtime.

import numpy as np
import onnx
import onnxruntime as ort
from onnx import TensorProto, helper


def main():
    x = helper.make_tensor_value_info("x", TensorProto.FLOAT, [None, None, None, None])
    sizes_keep_aspect = helper.make_tensor_value_info(
        "sizes_keep_aspect", TensorProto.INT64, [4]
    )
    sizes_stretch = helper.make_tensor_value_info(
        "sizes_stretch", TensorProto.INT64, [4]
    )
    y_keep_aspect = helper.make_tensor_value_info(
        "y_keep_aspect", TensorProto.FLOAT, [None, None, None, None]
    )
    y_stretch = helper.make_tensor_value_info(
        "y_stretch", TensorProto.FLOAT, [None, None, None, None]
    )

    keep_aspect = helper.make_node(
        "Resize",
        ["x", "", "", "sizes_keep_aspect"],
        ["y_keep_aspect"],
        mode="nearest",
        coordinate_transformation_mode="half_pixel",
        nearest_mode="floor",
        keep_aspect_ratio_policy="not_smaller",
    )
    stretch = helper.make_node(
        "Resize",
        ["x", "", "", "sizes_stretch"],
        ["y_stretch"],
        mode="nearest",
        coordinate_transformation_mode="half_pixel",
        nearest_mode="floor",
    )

    graph = helper.make_graph(
        [keep_aspect, stretch],
        "resize_nearest_runtime_axes_graph",
        [x, sizes_keep_aspect, sizes_stretch],
        [y_keep_aspect, y_stretch],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, "resize_nearest_runtime_axes.onnx")

    session = ort.InferenceSession(model.SerializeToString())
    data = np.zeros((1, 3, 10, 10), dtype=np.float32)
    for c in range(3):
        data[0, c, :, :] = float(c + 1)
    y_ka, y_st = session.run(
        None,
        {
            "x": data,
            "sizes_keep_aspect": np.array([1, 3, 11, 11], dtype=np.int64),
            "sizes_stretch": np.array([2, 2, 5, 5], dtype=np.int64),
        },
    )
    print("y_keep_aspect shape:", y_ka.shape, "channels:", y_ka[0, :, 0, 0].tolist())
    print("y_stretch shape:", y_st.shape, "channels:", y_st[:, :, 0, 0].tolist())


if __name__ == "__main__":
    main()
