#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

# Used to generate the ReverseSequence ONNX test models

import numpy as np
import onnx
from onnx import helper, TensorProto
from onnx.reference import ReferenceEvaluator

OPSET = 10


def build_model(
    name, elem_type, shape, batch_size, inputs=("input", "sequence_lens"), **attrs
):
    x = helper.make_tensor_value_info(inputs[0], elem_type, shape)
    lens = helper.make_tensor_value_info(inputs[1], TensorProto.INT64, [batch_size])
    y = helper.make_tensor_value_info("output", elem_type, shape)
    node = helper.make_node(
        "ReverseSequence", list(inputs), ["output"], name=name, **attrs
    )
    graph = helper.make_graph([node], name, [x, lens], [y])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", OPSET)])


def run(model, file_name, x, lens):
    onnx.checker.check_model(model)
    onnx.save(model, file_name)
    names = [i.name for i in model.graph.input]
    out = ReferenceEvaluator(model).run(None, dict(zip(names, (x, lens))))[0]
    print(f"{file_name}:", out.tolist())


def main():
    # Default axes (time_axis=0, batch_axis=1) on an int64 input.
    model = build_model("reverse_sequence_time_major", TensorProto.INT64, [4, 3], 3)
    x = np.arange(12, dtype=np.int64).reshape(4, 3)
    run(model, "reverse_sequence_time_major.onnx", x, np.array([4, 2, 1], dtype=np.int64))

    # Inputs named like temporaries of the generated code.
    model = build_model(
        "reverse_sequence_names", TensorProto.INT64, [4, 3], 3, inputs=("lens", "dims")
    )
    run(model, "reverse_sequence_names.onnx", x, np.array([4, 2, 1], dtype=np.int64))

    # Batch-major rank 3 input: the trailing feature dim moves with each time step.
    model = build_model(
        "reverse_sequence_batch_major",
        TensorProto.FLOAT,
        [2, 4, 2],
        2,
        batch_axis=0,
        time_axis=1,
    )
    x = np.arange(16, dtype=np.float32).reshape(2, 4, 2)
    run(model, "reverse_sequence_batch_major.onnx", x, np.array([3, 4], dtype=np.int64))


if __name__ == "__main__":
    main()
