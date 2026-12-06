"""Two ONNX exports of the same weights: same initializer tensors (by content), same node op sequence, same I/O."""
import hashlib, json, sys
import onnx
from onnx import numpy_helper
def summary(p):
    m = onnx.load(p)
    inits = sorted(hashlib.sha256(numpy_helper.to_array(t).tobytes() + str(numpy_helper.to_array(t).shape).encode()).hexdigest() for t in m.graph.initializer)
    consts = sorted(hashlib.sha256(numpy_helper.to_array(a.t).tobytes()).hexdigest() for n in m.graph.node if n.op_type == "Constant" for a in n.attribute if a.name == "value")
    return {"io": [i.name for i in m.graph.input] + [o.name for o in m.graph.output], "ops": [n.op_type for n in m.graph.node],
            "inits": inits, "consts": consts, "opset": [(o.domain, o.version) for o in m.opset_import], "producer": m.producer_version}
a, b = summary(sys.argv[1]), summary(sys.argv[2])
print(json.dumps({"same_io": a["io"] == b["io"], "same_op_sequence": a["ops"] == b["ops"], "nodes": [len(a["ops"]), len(b["ops"])],
                  "same_initializers": a["inits"] == b["inits"], "initializers": [len(a["inits"]), len(b["inits"])],
                  "same_constants": a["consts"] == b["consts"], "opset": [a["opset"], b["opset"]], "producer": [a["producer"], b["producer"]]}))
