#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "numpy",
#   "onnx==1.23.2",
# ]
# ///

# used to generate models: prelu_last_dim_slope.onnx, prelu_channels_last_slope.onnx,
# prelu_elementwise_slope.onnx, prelu_legacy_channel_slope.onnx,
# prelu_legacy_runtime_channel_slope.onnx

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

OUTPUT = Path(__file__).resolve().parent
SHAPE = [1, 3, 2, 3]


def build_model(name, slope, opset, runtime_slope=False):
    inputs = [helper.make_tensor_value_info("x", TensorProto.FLOAT, SHAPE)]
    initializers = []
    if runtime_slope:
        inputs.append(helper.make_tensor_value_info("slope", TensorProto.FLOAT, slope.shape))
    else:
        initializers.append(numpy_helper.from_array(slope, "slope"))

    graph = helper.make_graph(
        [helper.make_node("PRelu", ["x", "slope"], ["y"])],
        name,
        inputs,
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, SHAPE)],
        initializers,
    )
    model = helper.make_model(
        graph, opset_imports=[helper.make_opsetid("", opset)], ir_version=10
    )
    onnx.checker.check_model(model, full_check=True)
    return model


def main():
    x = -np.arange(1, 19, dtype=np.float32).reshape(SHAPE)
    per_dim = np.array([1.0, 2.0, 4.0], dtype=np.float32)

    # The channel axis and the last axis both have size 3, so a slope applied to the wrong one
    # gives wrong numbers rather than a shape error.
    for name, slope in [
        ("prelu_last_dim_slope", per_dim),
        ("prelu_channels_last_slope", per_dim.reshape(1, 1, 3)),
        ("prelu_elementwise_slope", np.arange(18, dtype=np.float32).reshape(3, 2, 3)),
    ]:
        model = build_model(name, slope, 16)
        onnx.save(model, OUTPUT / f"{name}.onnx")
        print(name, ReferenceEvaluator(model).run(None, {"x": x})[0].tolist())

    # Before opset 7 a 1-D slope is per channel. The reference evaluator only implements the
    # broadcasting form, so evaluate the equivalent [C, 1, 1] slope.
    for name, runtime_slope in [
        ("prelu_legacy_channel_slope", False),
        ("prelu_legacy_runtime_channel_slope", True),
    ]:
        onnx.save(build_model(name, per_dim, 6, runtime_slope), OUTPUT / f"{name}.onnx")
    reference = build_model("reference", per_dim.reshape(3, 1, 1), 16)
    print("prelu_legacy_*", ReferenceEvaluator(reference).run(None, {"x": x})[0].tolist())


if __name__ == "__main__":
    main()
