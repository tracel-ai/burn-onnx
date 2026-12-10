#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
#   "ml_dtypes",
# ]
# ///

# used to generate model: onnx-tests/tests/range/range_half.onnx
# Range in half precision: float16 with every bound at runtime, and bfloat16
# with a runtime limit and constant start/delta (lifted as static).

from pathlib import Path

import ml_dtypes
import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator


def main():
    bf16_start = numpy_helper.from_array(np.array(0.5, dtype=ml_dtypes.bfloat16), "bf16_start")
    bf16_delta = numpy_helper.from_array(np.array(0.25, dtype=ml_dtypes.bfloat16), "bf16_delta")
    nodes = [
        helper.make_node("Constant", [], ["bf16_start"], value=bf16_start),
        helper.make_node("Constant", [], ["bf16_delta"], value=bf16_delta),
        helper.make_node("Range", ["start", "limit", "delta"], ["f16_out"]),
        helper.make_node("Range", ["bf16_start", "bf16_limit", "bf16_delta"], ["bf16_out"]),
    ]
    graph = helper.make_graph(
        nodes,
        "range_half",
        [
            helper.make_tensor_value_info("start", TensorProto.FLOAT16, []),
            helper.make_tensor_value_info("limit", TensorProto.FLOAT16, []),
            helper.make_tensor_value_info("delta", TensorProto.FLOAT16, []),
            helper.make_tensor_value_info("bf16_limit", TensorProto.BFLOAT16, []),
        ],
        [
            helper.make_tensor_value_info("f16_out", TensorProto.FLOAT16, [None]),
            helper.make_tensor_value_info("bf16_out", TensorProto.BFLOAT16, [None]),
        ],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 11)])
    onnx.checker.check_model(model)
    onnx.save(model, Path(__file__).with_name("range_half.onnx"))

    feeds = {
        "start": np.array(1.0, dtype=np.float16),
        "limit": np.array(5.0, dtype=np.float16),
        "delta": np.array(1.5, dtype=np.float16),
        "bf16_limit": np.array(2.0, dtype=ml_dtypes.bfloat16),
    }
    f16_out, bf16_out = ReferenceEvaluator(model).run(None, feeds)
    print(f"f16_out: {f16_out.dtype} {f16_out.tolist()}")
    print(f"bf16_out: {bf16_out.dtype} {bf16_out.astype(np.float32).tolist()}")


if __name__ == "__main__":
    main()
