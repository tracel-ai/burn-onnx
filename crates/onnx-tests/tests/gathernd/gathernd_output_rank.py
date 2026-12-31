#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# used to generate model: gathernd_output_rank.onnx
#
# GatherND outputs whose rank the consumer doesn't pin: Reshape (float and bool) and a rank-0
# scalar. Expected values from onnx.reference.ReferenceEvaluator.

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


def main():
    data = helper.make_tensor_value_info("data", TensorProto.FLOAT, [2, 3])
    data_bool = helper.make_tensor_value_info("data_bool", TensorProto.BOOL, [2, 3])
    indices = helper.make_tensor_value_info("indices", TensorProto.INT64, [4, 2])
    index = helper.make_tensor_value_info("index", TensorProto.INT64, [2])
    output = helper.make_tensor_value_info("output", TensorProto.FLOAT, [2, 2])
    output_bool = helper.make_tensor_value_info("output_bool", TensorProto.BOOL, [2, 2])
    output_scalar = helper.make_tensor_value_info("output_scalar", TensorProto.FLOAT, [])
    shape = helper.make_tensor("shape", TensorProto.INT64, [2], [2, 2])
    nodes = [
        helper.make_node("GatherND", ["data", "indices"], ["gathered"]),
        helper.make_node("Reshape", ["gathered", "shape"], ["output"]),
        helper.make_node("GatherND", ["data_bool", "indices"], ["gathered_bool"]),
        helper.make_node("Reshape", ["gathered_bool", "shape"], ["output_bool"]),
        helper.make_node("GatherND", ["data", "index"], ["output_scalar"]),
    ]
    graph = helper.make_graph(
        nodes,
        "gathernd_output_rank_graph",
        [data, data_bool, indices, index],
        [output, output_bool, output_scalar],
        initializer=[shape],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 18)])
    model.ir_version = 8
    onnx.checker.check_model(model)
    onnx.save(model, "gathernd_output_rank.onnx")

    feed = {
        "data": np.array([[0, 1, 2], [3, 4, 5]], dtype=np.float32),
        "data_bool": np.array([[True, False, True], [False, True, False]]),
        "indices": np.array([[0, 1], [1, 1], [-1, 0], [0, 2]], dtype=np.int64),
        "index": np.array([1, 2], dtype=np.int64),
    }
    result, result_bool, scalar = ReferenceEvaluator(model).run(None, feed)
    print("output", result.tolist())
    print("output_bool", result_bool.tolist())
    print("output_scalar", scalar.tolist())


if __name__ == "__main__":
    main()
