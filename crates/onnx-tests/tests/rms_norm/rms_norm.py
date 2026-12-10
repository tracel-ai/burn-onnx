#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

"""Generate RMSNormalization over the last axis with a constant scale."""

import numpy as np
import onnx
from onnx import helper, TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator

OPSET_VERSION = 23


def main():
    np.random.seed(42)
    scale_init = numpy_helper.from_array(
        np.random.uniform(0.5, 1.5, 4).astype(np.float32), name="scale"
    )

    node = helper.make_node("RMSNormalization", ["X", "scale"], ["Y"])

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT, [2, 3, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT, [2, 3, 4])

    graph = helper.make_graph([node], "rms_norm", [X], [Y], initializer=[scale_init])
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, "rms_norm.onnx")

    test_input = np.arange(-12, 12, dtype=np.float32).reshape(2, 3, 4)
    (output_val,) = ReferenceEvaluator(model).run(None, {"X": test_input})
    print("Input:", repr(test_input))
    print("\nExpected output:")
    print(repr(output_val))


if __name__ == "__main__":
    main()
