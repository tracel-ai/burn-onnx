#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/slice/slice_one_runtime_bound.onnx
#
# Slices where only one of `starts` / `ends` is known at codegen time, all on
# the last axis so that ignoring `axes` gives a wrong result:
#   shape_tail:  x[:, :, -(T // 2):]  start computed from Shape
#   tensor_tail: x[:, :, start:]      start is a tensor input
#   tensor_head: x[:, :, 1:end]       end is a tensor input
# Both tails use ends = INT64_MAX, as PyTorch exports them.

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

INT64_MAX = np.iinfo(np.int64).max


def const(name: str, value):
    return numpy_helper.from_array(np.array(value, dtype=np.int64), name)


def main() -> None:
    nodes = [
        helper.make_node("Shape", ["x"], ["x_shape"]),
        helper.make_node("Gather", ["x_shape", "two"], ["length"], axis=0),
        helper.make_node("Div", ["length", "two"], ["half"]),
        helper.make_node("Neg", ["half"], ["neg_half"]),
        helper.make_node("Unsqueeze", ["neg_half", "zero"], ["shape_start"]),
        helper.make_node(
            "Slice", ["x", "shape_start", "to_end", "last_axis"], ["shape_tail"]
        ),
        helper.make_node(
            "Slice", ["x", "start", "to_end", "last_axis"], ["tensor_tail"]
        ),
        helper.make_node("Slice", ["x", "one", "end", "last_axis"], ["tensor_head"]),
    ]

    graph_def = helper.make_graph(
        nodes=nodes,
        name="SliceOneRuntimeBoundGraph",
        inputs=[
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2, "T"]),
            helper.make_tensor_value_info("start", TensorProto.INT64, [1]),
            helper.make_tensor_value_info("end", TensorProto.INT64, [1]),
        ],
        outputs=[
            helper.make_tensor_value_info("shape_tail", TensorProto.FLOAT, [1, 2, "A"]),
            helper.make_tensor_value_info(
                "tensor_tail", TensorProto.FLOAT, [1, 2, "B"]
            ),
            helper.make_tensor_value_info(
                "tensor_head", TensorProto.FLOAT, [1, 2, "C"]
            ),
        ],
        initializer=[
            const("two", 2),
            const("zero", [0]),
            const("one", [1]),
            const("to_end", [INT64_MAX]),
            const("last_axis", [2]),
        ],
    )

    model_def = helper.make_model(
        graph_def,
        producer_name="slice_one_runtime_bound",
        opset_imports=[helper.make_opsetid("", 16)],
    )
    onnx.checker.check_model(model_def)
    onnx.save(model_def, "slice_one_runtime_bound.onnx")

    outputs = ReferenceEvaluator(model_def).run(
        None,
        {
            "x": np.arange(12, dtype=np.float32).reshape(1, 2, 6),
            "start": np.array([-2], dtype=np.int64),
            "end": np.array([-1], dtype=np.int64),
        },
    )
    for name, value in zip(("shape_tail", "tensor_tail", "tensor_head"), outputs):
        print(f"{name}: {value.shape}\n{value}")


if __name__ == "__main__":
    main()
