#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: cast_scalar.onnx
#
# Cast on rank 0 graph inputs, which are native Rust scalars in the generated
# code: between float widths (including half types), between int widths, and to
# and from bool.

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto as T
from onnx import helper
from onnx.reference import ReferenceEvaluator


def main():
    inputs = {"f16": T.FLOAT16, "f32": T.FLOAT, "i32": T.INT32, "b": T.BOOL}
    casts = [
        ("f16", T.FLOAT, "f16_to_f32"),
        ("f16", T.BFLOAT16, "f16_to_bf16"),
        ("f16", T.INT64, "f16_to_i64"),
        ("f16", T.BOOL, "f16_to_bool"),
        ("f32", T.FLOAT16, "f32_to_f16"),
        ("f32", T.BOOL, "f32_to_bool"),
        ("i32", T.INT64, "i32_to_i64"),
        ("i32", T.FLOAT16, "i32_to_f16"),
        ("i32", T.BOOL, "i32_to_bool"),
        ("b", T.FLOAT, "bool_to_f32"),
        ("b", T.FLOAT16, "bool_to_f16"),
        ("b", T.INT32, "bool_to_i32"),
    ]
    graph = helper.make_graph(
        [helper.make_node("Cast", [i], [o], to=to) for i, to, o in casts],
        "cast_scalar",
        [helper.make_tensor_value_info(n, t, []) for n, t in inputs.items()],
        [helper.make_tensor_value_info(o, to, []) for _, to, o in casts],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 16)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).with_name("cast_scalar.onnx"))

    outputs = ReferenceEvaluator(model).run(
        None,
        {
            "f16": np.array(2.5, dtype=np.float16),
            "f32": np.array(-0.5, dtype=np.float32),
            "i32": np.array(-3, dtype=np.int32),
            "b": np.array(True),
        },
    )
    for (_, _, name), value in zip(casts, outputs):
        print(f"{name}: {value!r}")


if __name__ == "__main__":
    main()
