#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

"""Generate SwiGLU models with the default alpha and with alpha=0.5."""

import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.reference import ReferenceEvaluator

OPSET_VERSION = 28


def build(name, **attrs):
    node = helper.make_node("SwiGLU", ["A", "B"], ["Y"], **attrs)
    A = helper.make_tensor_value_info("A", TensorProto.FLOAT, [2, 3, 4])
    B = helper.make_tensor_value_info("B", TensorProto.FLOAT, [2, 3, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4])
    graph = helper.make_graph([node], name, [A, B], [Y])
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, f"{name}.onnx")
    return model


def main():
    np.random.seed(42)
    a = np.random.uniform(-3.0, 3.0, (2, 3, 4)).astype(np.float32)
    b = np.random.uniform(-2.0, 2.0, (2, 3, 4)).astype(np.float32)
    print("A:", repr(a))
    print("B:", repr(b))

    for name, attrs in [("swiglu", {}), ("swiglu_alpha", {"alpha": 0.5})]:
        model = build(name, **attrs)
        (y,) = ReferenceEvaluator(model).run(None, {"A": a, "B": b})
        print(f"\n{name} expected output:")
        print(repr(y))


if __name__ == "__main__":
    main()
