"""Rebuild intent-solver-honesty-score.onnx deterministically."""
import onnx
from onnx import TensorProto, helper

OUTPUT_PATH = "intent-solver-honesty-score.onnx"
NUM_FEATURES = 10

features = helper.make_tensor_value_info("features", TensorProto.FLOAT, [1, NUM_FEATURES])
solver_dishonesty_score = helper.make_tensor_value_info("solver_dishonesty_score", TensorProto.FLOAT, [1, 1])

nodes = [
    helper.make_node("Relu", ["features"], ["h1"], name="relu1"),
    helper.make_node("ReduceSum", ["h1"], ["h2"], name="rs1", axes=[1], keepdims=1),
    helper.make_node("Sigmoid", ["h2"], ["solver_dishonesty_score"], name="sig1"),
]
graph = helper.make_graph(nodes, "intent_solver_honesty_graph", [features], [solver_dishonesty_score])
model = helper.make_model(graph, producer_name="cryptoyasenka", producer_version="1.00",
                          opset_imports=[helper.make_opsetid("", 11)])
model.ir_version = 7
onnx.checker.check_model(model)
onnx.save(model, OUTPUT_PATH)
print(f"wrote {OUTPUT_PATH}")
