#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.23.2",
#   "numpy",
# ]
# ///

# used to generate models: attention_rank1_mask.onnx,
# attention_softmax_precision.onnx, attention_local_window_past.onnx,
# attention_bidirectional_window.onnx, attention_window_qk_output.onnx,
# attention_window_lengths.onnx
#
# - a rank-1 bool mask, which broadcasts right-aligned over [batch, heads, q, kv];
# - softmax_precision=DOUBLE with the post-softmax qk_matmul_output (mode 3) and
#   no KV cache outputs;
# - the opset 25 sliding window (left_window_size / right_window_size): a causal
#   window offset by a KV cache, a bidirectional window combined with a float
#   mask, a window on the hand-written path that exposes qk_matmul_output, and a
#   window over an external cache (nonpad_kv_seqlen), offset per batch.

import numpy as np
import onnx
from onnx import TensorProto, helper
from onnx.reference import ReferenceEvaluator


def seq(shape, scale):
    return (np.arange(np.prod(shape), dtype=np.float32).reshape(shape) * scale) % 1.7 - 0.8


def build(name, opset, inputs, outputs, node_inputs, node_outputs, feeds, **attrs):
    node = helper.make_node("Attention", node_inputs, node_outputs, **attrs)
    graph = helper.make_graph(
        [node],
        name,
        [helper.make_tensor_value_info(n, t, s) for n, t, s in inputs],
        [helper.make_tensor_value_info(n, TensorProto.FLOAT, s) for n, s in outputs],
    )
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", opset)])
    model.ir_version = 10
    onnx.checker.check_model(model)
    onnx.save(model, f"{name}.onnx")
    names = [n for n in node_outputs if n]
    for out_name, value in zip(names, ReferenceEvaluator(model).run(None, feeds)):
        print(f"{name} {out_name}: {np.round(value.astype(np.float64), 6).tolist()}")


def main():
    f = TensorProto.FLOAT
    build(
        "attention_rank1_mask",
        23,
        [
            ("q", f, [1, 2, 3, 4]),
            ("k", f, [1, 2, 4, 4]),
            ("v", f, [1, 2, 4, 4]),
            ("mask", TensorProto.BOOL, [4]),
        ],
        [("y", [1, 2, 3, 4])],
        ["q", "k", "v", "mask"],
        ["y"],
        {
            "q": seq([1, 2, 3, 4], 0.37),
            "k": seq([1, 2, 4, 4], 0.23),
            "v": seq([1, 2, 4, 4], 0.41),
            "mask": np.array([True, True, False, True]),
        },
    )
    build(
        "attention_softmax_precision",
        23,
        [
            ("q", f, [1, 2, 2, 4]),
            ("k", f, [1, 2, 3, 4]),
            ("v", f, [1, 2, 3, 4]),
            ("mask", TensorProto.BOOL, [2, 3]),
        ],
        [("y", [1, 2, 2, 4]), ("qk", [1, 2, 2, 3])],
        ["q", "k", "v", "mask"],
        ["y", "", "", "qk"],
        {
            "q": seq([1, 2, 2, 4], 1.37),
            "k": seq([1, 2, 3, 4], 1.23),
            "v": seq([1, 2, 3, 4], 0.41),
            # The first query hides every key, so its rows are zeros.
            "mask": np.array([[False, False, False], [True, False, True]]),
        },
        qk_matmul_output_mode=3,
        softmax_precision=TensorProto.DOUBLE,
    )
    build(
        "attention_local_window_past",
        25,
        [
            ("q", f, [1, 2, 3, 4]),
            ("k", f, [1, 2, 2, 4]),
            ("v", f, [1, 2, 2, 4]),
            ("past_k", f, [1, 2, 4, 4]),
            ("past_v", f, [1, 2, 4, 4]),
        ],
        [("y", [1, 2, 3, 4]), ("present_k", [1, 2, 6, 4]), ("present_v", [1, 2, 6, 4])],
        ["q", "k", "v", "", "past_k", "past_v"],
        ["y", "present_k", "present_v"],
        {
            "q": seq([1, 2, 3, 4], 0.37),
            "k": seq([1, 2, 2, 4], 0.23),
            "v": seq([1, 2, 2, 4], 0.41),
            "past_k": seq([1, 2, 4, 4], 0.29),
            "past_v": seq([1, 2, 4, 4], 0.53),
        },
        is_causal=1,
        left_window_size=2,
    )
    build(
        "attention_bidirectional_window",
        25,
        [
            ("q", f, [1, 1, 5, 4]),
            ("k", f, [1, 1, 5, 4]),
            ("v", f, [1, 1, 5, 4]),
            ("mask", f, [5, 5]),
        ],
        [("y", [1, 1, 5, 4])],
        ["q", "k", "v", "mask"],
        ["y"],
        {
            "q": seq([1, 1, 5, 4], 0.37),
            "k": seq([1, 1, 5, 4], 0.23),
            "v": seq([1, 1, 5, 4], 0.41),
            "mask": seq([5, 5], 0.61),
        },
        left_window_size=1,
        right_window_size=2,
    )
    build(
        "attention_window_qk_output",
        25,
        [
            ("q", f, [1, 2, 4, 4]),
            ("k", f, [1, 2, 4, 4]),
            ("v", f, [1, 2, 4, 4]),
        ],
        [("y", [1, 2, 4, 4]), ("qk", [1, 2, 4, 4])],
        ["q", "k", "v"],
        ["y", "", "", "qk"],
        {
            "q": seq([1, 2, 4, 4], 0.37),
            "k": seq([1, 2, 4, 4], 0.23),
            "v": seq([1, 2, 4, 4], 0.41),
        },
        is_causal=1,
        left_window_size=1,
        qk_matmul_output_mode=3,
    )
    build(
        "attention_window_lengths",
        25,
        [
            ("q", f, [2, 2, 2, 4]),
            ("k", f, [2, 2, 5, 4]),
            ("v", f, [2, 2, 5, 4]),
            ("mask", f, [1, 5]),
            ("lengths", TensorProto.INT64, [2]),
        ],
        [("y", [2, 2, 2, 4])],
        ["q", "k", "v", "mask", "", "", "lengths"],
        ["y"],
        {
            "q": seq([2, 2, 2, 4], 0.37),
            "k": seq([2, 2, 5, 4], 0.23),
            "v": seq([2, 2, 5, 4], 0.41),
            "mask": seq([1, 5], 0.61),
            "lengths": np.array([3, 5], dtype=np.int64),
        },
        is_causal=1,
        left_window_size=1,
    )


if __name__ == "__main__":
    main()
