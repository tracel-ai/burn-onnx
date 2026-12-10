#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# used to generate model: onnx-tests/tests/pad/pad_rank1_constant_value.onnx
# Tests Pad with constant_value given as a one-element 1-D tensor (shape [1]), which ONNX
# allows in place of a scalar. Covers a runtime graph input, a static initializer, and a
# runtime boolean value.

from pathlib import Path
import numpy as np
import onnx
from onnx import TensorProto, numpy_helper
from onnx.reference import ReferenceEvaluator
from onnx.checker import check_model
from onnx.helper import (
    make_model,
    make_node,
    make_graph,
    make_operatorsetid,
    make_tensor_value_info,
)


def main() -> None:
    inputs = [
        make_tensor_value_info("input_tensor", TensorProto.FLOAT, [2, 2]),
        make_tensor_value_info("constant_value", TensorProto.FLOAT, [1]),
        make_tensor_value_info("mask", TensorProto.BOOL, [2, 2]),
        make_tensor_value_info("mask_value", TensorProto.BOOL, [1]),
    ]
    outputs = [
        make_tensor_value_info("output_runtime", TensorProto.FLOAT, [4, 4]),
        make_tensor_value_info("output_static", TensorProto.FLOAT, [2, 4]),
        make_tensor_value_info("output_mask", TensorProto.BOOL, [2, 4]),
    ]

    pads = numpy_helper.from_array(np.array([1, 1, 1, 1], dtype=np.int64), name="pads")
    pads_cols = numpy_helper.from_array(
        np.array([0, 1, 0, 1], dtype=np.int64), name="pads_cols"
    )
    static_value = numpy_helper.from_array(
        np.array([-2.5], dtype=np.float32), name="static_value"
    )

    nodes = [
        make_node(
            "Pad",
            inputs=["input_tensor", "pads", "constant_value"],
            outputs=["output_runtime"],
            mode="constant",
        ),
        make_node(
            "Pad",
            inputs=["input_tensor", "pads_cols", "static_value"],
            outputs=["output_static"],
            mode="constant",
        ),
        make_node(
            "Pad",
            inputs=["mask", "pads_cols", "mask_value"],
            outputs=["output_mask"],
            mode="constant",
        ),
    ]

    graph = make_graph(
        nodes=nodes,
        name="PadRank1ConstantValueGraph",
        inputs=inputs,
        outputs=outputs,
        initializer=[pads, pads_cols, static_value],
    )

    onnx_model = make_model(graph, opset_imports=[make_operatorsetid("", 18)])
    check_model(onnx_model)

    sess = ReferenceEvaluator(onnx_model)
    input_tensor = np.array([[1.0, 2.0], [3.0, 4.0]], dtype=np.float32)
    constant_value = np.array([5.0], dtype=np.float32)
    output_runtime, output_static, output_mask = sess.run(
        None,
        {
            "input_tensor": input_tensor,
            "constant_value": constant_value,
            "mask": np.array([[True, False], [False, True]]),
            "mask_value": np.array([True]),
        },
    )
    print(f"output_runtime: {output_runtime.tolist()}")
    print(f"output_static: {output_static.tolist()}")
    print(f"output_mask: {output_mask.tolist()}")

    onnx.save(onnx_model, Path(__file__).with_name("pad_rank1_constant_value.onnx"))
    print("Generated pad_rank1_constant_value.onnx")


if __name__ == "__main__":
    main()
