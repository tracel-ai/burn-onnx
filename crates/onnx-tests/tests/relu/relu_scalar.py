#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: relu_scalar.onnx
#
# Relu on rank 0 graph inputs, which are native Rust scalars in the generated code.

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


def main():
    types = {
        "f32": TensorProto.FLOAT,
        "f16": TensorProto.FLOAT16,
        "i32": TensorProto.INT32,
    }
    graph = helper.make_graph(
        [helper.make_node("Relu", [n], [f"{n}_out"]) for n in types],
        "relu_scalar",
        [helper.make_tensor_value_info(n, t, []) for n, t in types.items()],
        [helper.make_tensor_value_info(f"{n}_out", t, []) for n, t in types.items()],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).with_name("relu_scalar.onnx"))

    session = ReferenceEvaluator(model)
    for sign in (1, -1):
        feeds = {
            "f32": np.array(1.5 * sign, dtype=np.float32),
            "f16": np.array(2.5 * sign, dtype=np.float16),
            "i32": np.array(3 * sign, dtype=np.int32),
        }
        print(feeds, "->", session.run(None, feeds))

    feeds["f32"] = np.array(np.nan, dtype=np.float32)
    feeds["f16"] = np.array(np.nan, dtype=np.float16)
    print(feeds, "->", session.run(None, feeds))


if __name__ == "__main__":
    main()
