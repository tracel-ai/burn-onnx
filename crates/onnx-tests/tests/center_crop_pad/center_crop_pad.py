#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# Used to generate the CenterCropPad ONNX test models

import numpy as np
import onnx
from onnx import helper, numpy_helper, TensorProto
from onnx.reference import ReferenceEvaluator

OPSET = 18


def build_static_model():
    """Constant target shape on all axes: crop axis 0 (4 -> 2), pad axis 1 by an odd amount (5 -> 8)."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 5])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 8])
    shape = numpy_helper.from_array(np.array([2, 8], dtype=np.int64), name="shape")
    node = helper.make_node("CenterCropPad", ["input", "shape"], ["output"], name="ccp")
    graph = helper.make_graph([node], "center_crop_pad_static", [x], [y], [shape])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def build_runtime_model():
    """Runtime target shape on negative axes of an int64 input; the last axis is untouched."""
    x = helper.make_tensor_value_info("input", TensorProto.INT64, [3, 6, 2])
    shape = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
    y = helper.make_tensor_value_info("output", TensorProto.INT64, [None, None, 2])
    node = helper.make_node(
        "CenterCropPad", ["input", "shape"], ["output"], name="ccp", axes=[-3, -2]
    )
    graph = helper.make_graph([node], "center_crop_pad_runtime", [x, shape], [y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def build_shared_shape_model():
    """The target shape is also read by Abs, which needs a tensor."""
    x = helper.make_tensor_value_info("input", TensorProto.FLOAT, [4, 5])
    shape = helper.make_tensor_value_info("shape", TensorProto.INT64, [2])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, None])
    z = helper.make_tensor_value_info("abs", TensorProto.INT64, [2])
    nodes = [
        helper.make_node("Abs", ["shape"], ["abs"], name="abs_node"),
        helper.make_node("CenterCropPad", ["input", "shape"], ["output"], name="ccp"),
    ]
    graph = helper.make_graph(nodes, "center_crop_pad_shared_shape", [x, shape], [y, z])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def build_dynamic_length_model():
    """The length of `shape` is unknown, so it stays a tensor. The inputs are
    named like temporaries of the generated code."""
    x = helper.make_tensor_value_info("target", TensorProto.FLOAT, [4, 5])
    shape = helper.make_tensor_value_info("dims", TensorProto.INT64, [None])
    y = helper.make_tensor_value_info("output", TensorProto.FLOAT, [None, None])
    node = helper.make_node("CenterCropPad", ["target", "dims"], ["output"], name="ccp")
    graph = helper.make_graph([node], "center_crop_pad_dynamic_length", [x, shape], [y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def main():
    static = build_static_model()
    onnx.checker.check_model(static)
    onnx.save(static, "center_crop_pad_static.onnx")
    x = np.arange(20, dtype=np.float32).reshape(4, 5)
    print("static output:", ReferenceEvaluator(static).run(None, {"input": x})[0].tolist())

    runtime = build_runtime_model()
    onnx.checker.check_model(runtime)
    onnx.save(runtime, "center_crop_pad_runtime.onnx")
    x = np.arange(36, dtype=np.int64).reshape(3, 6, 2)
    shape = np.array([5, 3], dtype=np.int64)
    out = ReferenceEvaluator(runtime).run(None, {"input": x, "shape": shape})[0]
    print("runtime output:", out.tolist())

    shared = build_shared_shape_model()
    onnx.checker.check_model(shared)
    onnx.save(shared, "center_crop_pad_shared_shape.onnx")
    x = np.arange(20, dtype=np.float32).reshape(4, 5)
    shape = np.array([2, 8], dtype=np.int64)
    out = ReferenceEvaluator(shared).run(None, {"input": x, "shape": shape})
    print("shared shape output:", [o.tolist() for o in out])

    dynamic = build_dynamic_length_model()
    onnx.checker.check_model(dynamic)
    onnx.save(dynamic, "center_crop_pad_dynamic_length.onnx")
    out = ReferenceEvaluator(dynamic).run(None, {"target": x, "dims": shape})[0]
    print("dynamic length output:", out.tolist())


if __name__ == "__main__":
    main()
