#!/usr/bin/env -S uv run --script

# /// script
# dependencies = [
#   "onnx==1.19.0",
#   "numpy",
# ]
# ///

"""Sibling If nodes and root constants in a graph large enough to be partitioned.

Branch constants are rank 1 and root constants rank 2, so a branch that reads the field of
another constant does not compile. The sign flips make the result depend on every constant
being applied at its own step.
"""

from pathlib import Path

import numpy as np
import onnx
from onnx import TensorProto, helper, numpy_helper
from onnx.reference import ReferenceEvaluator

STEPS = 60  # 4 root nodes each, above the 200 node partitioning threshold


def constant(name, value):
    tensor = numpy_helper.from_array(np.array(value, dtype=np.float32), f"{name}_value")
    return helper.make_node("Constant", [], [name], value=tensor)


def branch(name, state, value):
    nodes = [
        constant(f"{name}_c", value),
        helper.make_node("Add", [state, f"{name}_c"], [f"{name}_out"]),
    ]
    output = helper.make_tensor_value_info(f"{name}_out", TensorProto.FLOAT, [3, 2])
    return helper.make_graph(nodes, name, [], [output])


def build_model():
    rng = np.random.RandomState(42)
    nodes = []
    state = "x"
    for i in range(STEPS):
        then_value, else_value = rng.randint(1, 10, (2, 2))
        signs = rng.choice([-1, 1], (3, 1))
        nodes += [
            helper.make_node(
                "If",
                ["cond"],
                [f"if_{i}"],
                then_branch=branch(f"then_{i}", state, then_value),
                else_branch=branch(f"else_{i}", state, else_value),
            ),
            constant(f"signs_{i}", signs),
            helper.make_node("Mul", [f"if_{i}", f"signs_{i}"], [f"mul_{i}"]),
            helper.make_node("Neg", [f"mul_{i}"], [f"neg_{i}"]),
        ]
        state = f"neg_{i}"

    graph = helper.make_graph(
        nodes,
        "if_partitioned_constants",
        [
            helper.make_tensor_value_info("x", TensorProto.FLOAT, [3, 2]),
            helper.make_tensor_value_info("cond", TensorProto.BOOL, []),
        ],
        [helper.make_tensor_value_info(state, TensorProto.FLOAT, [3, 2])],
    )
    model = helper.make_model(
        graph, ir_version=8, opset_imports=[helper.make_opsetid("", 16)]
    )
    onnx.checker.check_model(model)
    return model


def main():
    model = build_model()
    onnx.save(model, Path(__file__).with_suffix(".onnx"))
    x = np.arange(6, dtype=np.float32).reshape(3, 2)
    for cond in (True, False):
        (y,) = ReferenceEvaluator(model).run(None, {"x": x, "cond": np.array(cond)})
        print(f"cond={cond}:", y.tolist())


if __name__ == "__main__":
    main()
