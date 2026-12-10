#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: maxpool2d_int.onnx
#
# 2D MaxPool on integer inputs (opset 12+): uint8 without indices, and int8 with
# the Indices output and negative values next to the padding.

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


def main():
    xu = helper.make_tensor_value_info("xu", TensorProto.UINT8, [1, 2, 4, 4])
    xi = helper.make_tensor_value_info("xi", TensorProto.INT8, [1, 2, 4, 4])
    outputs = [
        helper.make_tensor_value_info("yu", TensorProto.UINT8, [1, 2, 2, 2]),
        helper.make_tensor_value_info("yi", TensorProto.INT8, [1, 2, 2, 2]),
        helper.make_tensor_value_info("ii", TensorProto.INT64, [1, 2, 2, 2]),
    ]
    attrs = dict(kernel_shape=[3, 3], strides=[2, 2], pads=[1, 1, 1, 1])
    nodes = [
        helper.make_node("MaxPool", ["xu"], ["yu"], **attrs),
        helper.make_node("MaxPool", ["xi"], ["yi", "ii"], **attrs),
    ]
    graph = helper.make_graph(nodes, "maxpool2d_int", [xu, xi], outputs)
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 12)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, "maxpool2d_int.onnx")

    np.random.seed(42)
    xu_data = np.random.randint(0, 256, size=(1, 2, 4, 4)).astype(np.uint8)
    xi_data = np.random.randint(-128, 0, size=(1, 2, 4, 4)).astype(np.int8)
    yu, yi, ii = ReferenceEvaluator(model).run(None, {"xu": xu_data, "xi": xi_data})
    print(f"xu: {xu_data.tolist()}")
    print(f"xi: {xi_data.tolist()}")
    print(f"yu: {yu.tolist()}")
    print(f"yi: {yi.tolist()}")
    print(f"ii: {ii.tolist()}")


if __name__ == "__main__":
    main()
