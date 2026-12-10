#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

"""Generate float16 RMSNormalization over axes [1, 2] with a runtime scale.

stash_type keeps its default (float32), so the RMS is computed in float32 and cast
back to float16 before the scale multiplication.
"""

import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.reference import ReferenceEvaluator

OPSET_VERSION = 23


def main():
    node = helper.make_node(
        "RMSNormalization", ["X", "scale"], ["Y"], axis=1, epsilon=0.5
    )

    X = helper.make_tensor_value_info("X", TensorProto.FLOAT16, [2, 3, 4])
    scale = helper.make_tensor_value_info("scale", TensorProto.FLOAT16, [3, 4])
    Y = helper.make_tensor_value_info("Y", TensorProto.FLOAT16, [2, 3, 4])

    graph = helper.make_graph([node], "rms_norm_f16_axis", [X, scale], [Y])
    model = helper.make_model(
        graph, opset_imports=[helper.make_operatorsetid("", OPSET_VERSION)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, "rms_norm_f16_axis.onnx")

    np.random.seed(42)
    test_input = np.random.uniform(-2.0, 2.0, (2, 3, 4)).astype(np.float16)
    test_scale = np.random.uniform(0.5, 1.5, (3, 4)).astype(np.float16)
    (output_val,) = ReferenceEvaluator(model).run(
        None, {"X": test_input, "scale": test_scale}
    )
    print("Input:", repr(test_input))
    print("Scale:", repr(test_scale))
    print("\nExpected output:")
    print(repr(output_val))


if __name__ == "__main__":
    main()
