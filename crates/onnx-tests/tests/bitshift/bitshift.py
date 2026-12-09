#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# used to generate all bitshift ONNX models

import numpy as np
import onnx
from onnx.reference import ReferenceEvaluator


def build_model(
    name,
    input1_shape,
    input2_shape,
    output_shape,
    direction,
    elem_type=onnx.TensorProto.INT32,
    opset=18,
):
    """
    Build a BitShift ONNX model with specified input/output shapes and direction.

    Args:
        name: Name of the model (used for file naming)
        input1_shape: Shape of first input ([] for scalar)
        input2_shape: Shape of second input ([] for scalar)
        output_shape: Shape of output ([] for scalar)
        direction: "LEFT" or "RIGHT"
    """
    op_type = "BitShift"

    nodes = [
        onnx.helper.make_node(
            op_type,
            inputs=["input1", "input2"],
            outputs=["output"],
            name=f"/{op_type}",
            direction=direction,
        ),
    ]

    inputs = [
        onnx.helper.make_value_info(
            name="input1",
            type_proto=onnx.helper.make_tensor_type_proto(
                elem_type=elem_type, shape=input1_shape
            ),
        ),
        onnx.helper.make_value_info(
            name="input2",
            type_proto=onnx.helper.make_tensor_type_proto(
                elem_type=elem_type, shape=input2_shape
            ),
        ),
    ]

    outputs = [
        onnx.helper.make_value_info(
            name="output",
            type_proto=onnx.helper.make_tensor_type_proto(
                elem_type=elem_type, shape=output_shape
            ),
        )
    ]

    model = onnx.helper.make_model(
        ir_version=8,
        opset_imports=[onnx.helper.make_operatorsetid("", opset)],
        graph=onnx.helper.make_graph(
            name="main_graph",
            nodes=nodes,
            inputs=inputs,
            outputs=outputs,
            initializer=[],
        ),
    )

    onnx.checker.check_model(model)
    onnx.save(model, f"{name}.onnx")
    print(f"Finished exporting model to {name}.onnx")
    return model


def build_operand_reuse_model():
    """
    Both operands are the same value, and operands are named like the temporaries in the
    generated code (`value`, `shift`, `out_of_range`).
    """
    vi = onnx.helper.make_tensor_value_info
    i32 = onnx.TensorProto.INT32
    node = onnx.helper.make_node
    graph = onnx.helper.make_graph(
        [
            node("BitShift", ["a", "a"], ["self_left"], direction="LEFT"),
            node("BitShift", ["b", "b"], ["self_right"], direction="RIGHT"),
            node("BitShift", ["out_of_range", "shift"], ["named_left"], direction="LEFT"),
            node("BitShift", ["shift", "value"], ["named_right"], direction="RIGHT"),
        ],
        "bitshift_operand_reuse",
        [vi(n, i32, [3]) for n in ("a", "b", "value", "shift", "out_of_range")],
        [vi(n, i32, [3]) for n in ("self_left", "self_right", "named_left", "named_right")],
    )
    model = onnx.helper.make_model(
        graph, ir_version=8, opset_imports=[onnx.helper.make_operatorsetid("", 28)]
    )
    onnx.checker.check_model(model)
    onnx.save(model, "bitshift_operand_reuse.onnx")
    return model


if __name__ == "__main__":
    # Define all model configurations
    configs = [
        # (name, input1_shape, input2_shape, output_shape, direction)
        ("bitshift_left", [4], [4], [4], "LEFT"),
        ("bitshift_right", [4], [4], [4], "RIGHT"),
        ("bitshift_left_scalar", [4], [], [4], "LEFT"),
        ("bitshift_right_scalar", [4], [], [4], "RIGHT"),
        ("scalar_bitshift_left", [], [4], [4], "LEFT"),
        ("scalar_bitshift_right", [], [4], [4], "RIGHT"),
        ("scalar_bitshift_left_scalar", [], [], [], "LEFT"),
        ("scalar_bitshift_right_scalar", [], [], [], "RIGHT"),
    ]

    models = {config[0]: build_model(*config) for config in configs}

    # Opset 28 defines shifts by a negative amount or by at least the bit width:
    # the result is the sign fill alone (0, or -1 for a right shift of a negative
    # signed value). Signed types are allowed from opset 28.
    i8, i32, u8 = onnx.TensorProto.INT8, onnx.TensorProto.INT32, onnx.TensorProto.UINT8
    out_of_range_configs = [
        ("bitshift_left_out_of_range", [2, 3], [1, 3], [2, 3], "LEFT", i8, 28),
        ("bitshift_right_out_of_range", [2, 3], [1, 3], [2, 3], "RIGHT", i8, 28),
        ("bitshift_left_scalar_out_of_range", [4], [], [4], "LEFT", i32, 28),
        ("bitshift_right_scalar_out_of_range", [4], [], [4], "RIGHT", i32, 28),
        ("bitshift_left_uint8_out_of_range", [4], [4], [4], "LEFT", u8, 28),
        ("bitshift_right_uint8_out_of_range", [4], [4], [4], "RIGHT", u8, 28),
    ]
    for config in out_of_range_configs:
        models[config[0]] = build_model(*config)

    # Reference outputs for the out-of-range cases, used inline in mod.rs.
    x_i8 = np.array([[-8, 4, -1], [64, -128, 3]], dtype=np.int8)
    y_i8 = np.array([[-1, 8, 100]], dtype=np.int8)
    x_i32 = np.array([-8, 4, -1, 7], dtype=np.int32)
    x_u8 = np.array([255, 128, 1, 3], dtype=np.uint8)
    y_u8 = np.array([8, 7, 200, 1], dtype=np.uint8)
    cases = [
        ("bitshift_left_out_of_range", x_i8, y_i8),
        ("bitshift_right_out_of_range", x_i8, y_i8),
        ("bitshift_left_scalar_out_of_range", x_i32, np.int32(32)),
        ("bitshift_left_scalar_out_of_range", x_i32, np.int32(-1)),
        ("bitshift_right_scalar_out_of_range", x_i32, np.int32(40)),
        ("bitshift_right_scalar_out_of_range", x_i32, np.int32(-3)),
        ("bitshift_left_uint8_out_of_range", x_u8, y_u8),
        ("bitshift_right_uint8_out_of_range", x_u8, y_u8),
        # Existing int32 models with a scalar shifted value or scalar operands.
        (
            "scalar_bitshift_left",
            np.int32(-3),
            np.array([-1, 0, 31, 32], dtype=np.int32),
        ),
        (
            "scalar_bitshift_right",
            np.int32(-3),
            np.array([-1, 0, 31, 32], dtype=np.int32),
        ),
        ("scalar_bitshift_left_scalar", np.int32(5), np.int32(32)),
        ("scalar_bitshift_right_scalar", np.int32(-5), np.int32(-1)),
        ("scalar_bitshift_right_scalar", np.int32(5), np.int32(33)),
    ]
    for name, x, y in cases:
        (z,) = ReferenceEvaluator(models[name]).run(
            None, {"input1": np.asarray(x), "input2": np.asarray(y)}
        )
        print(f"{name}: x={np.asarray(x).tolist()} y={np.asarray(y).tolist()} -> {z.tolist()}")

    inputs = {
        "a": [1, 3, 32],
        "b": [-1, 1, 9],
        "value": [1, 32, -1],
        "shift": [2, -4, 33],
        "out_of_range": [5, 6, 7],
    }
    outputs = ReferenceEvaluator(build_operand_reuse_model()).run(
        None, {k: np.array(v, dtype=np.int32) for k, v in inputs.items()}
    )
    print("bitshift_operand_reuse:", [o.tolist() for o in outputs])
