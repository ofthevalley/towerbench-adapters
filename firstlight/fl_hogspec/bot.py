"""FirstLight Hog 2.6 specialist 2 as a crforge seat player.

The loop is General's ``fl_crforge.bot.FirstLightBot`` with no change: same translator, same V4 tensorizer,
same ONNX binding and recurrent state, same deterministic decoder (FirstLight's evaluate.py default, argmax),
first decision at tick 90, first play of the decoded sequence. Only the ONNX session is different: it is
registered in fl_crforge's model cache under the name ``hog26_s2`` (fl_crforge's files are not edited, so
General's behaviour and its adapter hash stay as rated).
"""
from __future__ import annotations

from fl_crforge import bot as _B
from fl_crforge import runtime as _RT

from . import runtime as HS


class SpecModel(_B.Model):
    """fl_crforge.bot.Model for the specialist's ONNX file (same session options, binding and schema)."""

    def __init__(self, threads=1):  # noqa: D107 - mirrors Model.__init__ with another file
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(HS.model_path()), o, providers=["CPUExecutionProvider"])
        binding = _RT.load_json(_RT.BINDING)
        self.inputs = binding["inputs"]
        self.outputs = [row["onnx_name"] for row in binding["outputs"]]
        self.schema = _RT.load_json(_RT.SCHEMA)
        names = [i.name for i in self.session.get_inputs()]
        outs = [o.name for o in self.session.get_outputs()]
        if names != [row["onnx_name"] for row in self.inputs] or outs != self.outputs:
            raise ValueError("specialist ONNX does not have General's binding")


def register(threads=1):
    key = (threads, HS.NAME)
    if key not in _B._MODEL:
        _B._MODEL[key] = SpecModel(threads)
    return _B._MODEL[key]


class HogSpecBot(_B.FirstLightBot):
    def __init__(self, vector, seat, decks, slots, episode_id="crforge", threads=1):
        register(threads)
        super().__init__(vector, seat, decks, slots, episode_id=episode_id, threads=threads, model_name=HS.NAME)
        # Report (never act on) whether this seat holds the deck the specialist trained with.
        forms = {0: "normal", 1: "evo", 2: "hero"}
        own = {c: forms.get(int(f) & 3, str(f)) for c, f in zip(decks[seat], slots[seat])}
        self.stats["training_deck"] = int(own == HS.TRAINING_DECK)
