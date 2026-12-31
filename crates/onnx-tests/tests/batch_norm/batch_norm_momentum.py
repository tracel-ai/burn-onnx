#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# BatchNormalization with a non-default momentum. ONNX weights the previous running
# statistics by `momentum`, while Burn weights the new batch by it. Momentum has no effect
# on inference, so the reference values come from one training step (training_mode=1)
# followed by inference with the updated running statistics.

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

SCALE = np.array([1.0, 2.0], dtype=np.float32)
BIAS = np.array([0.0, 1.0], dtype=np.float32)


def build(mean, var, training):
    outputs = {"y": [2, 2, 2]}
    if training:
        outputs |= {"running_mean": [2], "running_var": [2]}
    node = helper.make_node(
        "BatchNormalization",
        ["x", "scale", "bias", "mean", "var"],
        list(outputs),
        momentum=0.75,
        training_mode=int(training),
    )
    graph = helper.make_graph(
        [node],
        "batch_norm_momentum",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [2, 2, 2])],
        [
            helper.make_tensor_value_info(name, TensorProto.FLOAT, shape)
            for name, shape in outputs.items()
        ],
        initializer=[
            numpy_helper.from_array(SCALE, "scale"),
            numpy_helper.from_array(BIAS, "bias"),
            numpy_helper.from_array(mean, "mean"),
            numpy_helper.from_array(var, "var"),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    onnx.checker.check_model(model)
    return model


def main():
    mean = np.array([0.0, 1.0], dtype=np.float32)
    var = np.array([1.0, 4.0], dtype=np.float32)
    x = np.array(
        [[[1.0, 3.0], [-2.0, 0.0]], [[5.0, 7.0], [2.0, 4.0]]], dtype=np.float32
    )

    onnx.save(build(mean, var, training=False), "batch_norm_momentum.onnx")

    training = ReferenceEvaluator(build(mean, var, training=True))
    _, mean, var = training.run(None, {"x": x})
    (y,) = ReferenceEvaluator(build(mean, var, training=False)).run(None, {"x": x})
    print("Input:", x.tolist())
    print("Running mean after one training step:", mean.tolist())
    print("Running var after one training step:", var.tolist())
    print("Inference output after one training step:", y.tolist())


if __name__ == "__main__":
    main()
