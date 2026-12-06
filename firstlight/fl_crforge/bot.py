"""FirstLight's General model as a crforge seat player.

Each decision (crforge steps 5 ticks, FirstLight's own decision period):

    crforge seat observation + mask
      -> SeatTranslator (ObservationV1, fair view)
      -> FirstLight's V4 tensorizer (89 tensors)
      -> the General ONNX model with its recurrent state (FL-Royale's RecurrentPolicy, re-implemented)
      -> FirstLight's V4 decoder (deterministic, no forced plays)
      -> the first play or ability of the decoded sequence -> one crforge action

As in FirstLight's own evaluation loop, the model is first asked at tick 90; before that the frames
are only tensorized (the tensorizer keeps history). The decoded sequence's delay offset and any second
micro-action are dropped: crforge takes one action a decision and runs every play 20 ticks later.
"""
from __future__ import annotations

import os
import time

import numpy as np

from . import runtime as RT
from .translate import SeatTranslator, maps

from native_runner.contracts import EpisodeConfigV1, ObservationV1  # noqa: E402
from native_runner.training.v4 import tensorizer as _TZ  # noqa: E402
from native_runner.training.v4.decoding import decode_action_sequence_v4  # noqa: E402
from native_runner.training.v4.factory import build_episode_tensorizer_v4  # noqa: E402
from native_runner.training.v4.tensors import ActionSequenceV4  # noqa: E402

FIRST_DECISION_TICK = 90
_MODEL = {}


class Model:
    """One ONNX session, shared by every seat of the process (intra-op threads capped)."""

    def __init__(self, threads=1, name="general"):
        import onnxruntime as ort
        ort.set_default_logger_severity(3)
        o = ort.SessionOptions()
        o.intra_op_num_threads = threads
        o.inter_op_num_threads = 1
        o.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        self.session = ort.InferenceSession(str(RT.model_path(name)), o, providers=["CPUExecutionProvider"])
        binding = RT.load_json(RT.BINDING)
        self.inputs = binding["inputs"]
        self.outputs = [row["onnx_name"] for row in binding["outputs"]]
        self.schema = RT.load_json(RT.SCHEMA)


def model(threads=1, name=None):
    name = name or os.environ.get("FL_MODEL", "general")
    if (threads, name) not in _MODEL:
        _MODEL[(threads, name)] = Model(threads, name)
    return _MODEL[(threads, name)]


class FirstLightBot:
    """One seat of one crforge battle."""

    def __init__(self, vector, seat, decks, slots, episode_id="crforge", threads=1, model_name=None):
        """vector: the crforge VectorBattle (its schema and vocabulary are read once); seat: 0 or 1;
        decks/slots: per side, the deck's card names and slot flags as given to reset; model_name:
        "general" (default, or FL_MODEL), "il" or "active_il". Call act(observation, mask) each decision."""
        self.seat = seat
        self.s = vector.schema
        voc = vector.metadata["vocabulary"]
        self.tr = SeatTranslator(self.s, voc["names"], voc["buff_names"], seat, decks, slots, episode_id)
        m = maps()
        ids = [tuple(m["deck_card"][n] for n in decks[o]) for o in (0, 1)]
        forms = [tuple(int(f) & 3 for f in slots[o]) for o in (0, 1)]
        episode = EpisodeConfigV1(ruleset_id="crforge-16635", deck0=ids[0], deck1=ids[1], seed=0,
                                  tags={"deck0_form_availability": forms[0], "deck1_form_availability": forms[1]})
        self.tensorizer = build_episode_tensorizer_v4(episode, actor_owner=seat)
        self.tensorizer.reject_unknown_public_semantics = False
        self.model = model(threads, model_name)
        self.hidden = np.zeros((1, 512), np.float32)
        self.cell = np.zeros((1, 512), np.float32)
        self.first = True
        self.started = False
        self.last = None
        self.stats = {"decisions": 0, "plays": 0, "abilities": 0, "off_mask": 0, "no_tile": 0, "dropped_second": 0,
                      "errors": 0, "last_error": None, "infer_ms": 0.0, "translate_ms": 0.0}

    # ---- one decision
    def act(self, obs, mask):
        t0 = time.perf_counter()
        for name in ("last_refusal", "last_run_refusal", "last_ability_run_refusal"):
            code = int(obs[self.s.header[name][0]])
            if code:
                self.stats[f"{name}:{self.s.refusals.get(code, code)}"] = self.stats.get(f"{name}:{self.s.refusals.get(code, code)}", 0) + 1
        d = self.tr.observe(obs, mask)
        try:
            return self._decide(d, mask, t0)
        except Exception as error:
            # One bad frame must not silence the bot: retry it without champion abilities, else wait.
            self.stats["errors"] += 1
            self.stats["last_error"] = f"{type(error).__name__}: {error}"[:400]
            for p in d["players"]:
                if p["owner"] == self.seat:
                    p["ability_runtime_states"] = []
            d["action_mask"]["ability_sources"] = []
            d["action_mask"]["kinds"]["activate_ability"] = False
            try:
                action = self._decide(d, mask, t0)
                self.stats["ability_fallback"] = self.stats.get("ability_fallback", 0) + 1
                return action
            except Exception as error2:
                self.stats["last_error"] = f"{type(error2).__name__}: {error2}"[:400]
                self.stats["waited_on_error"] = self.stats.get("waited_on_error", 0) + 1
                return 0

    def _decide(self, d, mask, t0):
        observation = ObservationV1.from_mapping(d)
        if not self.started:
            e = d["players"][self.seat]["elixir_exact"]   # both sides start equal (the game mode's start)
            self.tensorizer.start_episode(observation, initial_elixir={0: e, 1: e})
            self.started = True
        batch = self.tensorizer.tensorize(observation, validate=False)
        self.stats["translate_ms"] += (time.perf_counter() - t0) * 1000
        self.last = (d, observation, batch)
        if d["tick"] < FIRST_DECISION_TICK or d["terminal"]["ended"]:
            return 0
        t1 = time.perf_counter()
        decision = self._infer(batch)
        self.stats["infer_ms"] += (time.perf_counter() - t1) * 1000
        self.stats["decisions"] += 1
        decoded = self._decode(decision, batch, observation)
        return self._to_action(decoded, d, mask)

    def _infer(self, batch):
        m = self.model
        feed = {}
        dtypes = {"float32": np.float32, "int64": np.int64, "uint8": np.uint8}
        for spec, bind in zip(m.schema["inputs"][:89], m.inputs[:89]):
            value = batch
            for part in spec["name"].split("."):
                value = getattr(value, part)
            src = value.detach().cpu().numpy() if hasattr(value, "detach") else np.asarray(value)
            shape = tuple(spec["shape"])
            if src.ndim != len(shape) or any(a > b for a, b in zip(src.shape, shape)):
                raise ValueError(f"input exceeds the model's shape: {spec['name']}: {src.shape} -> {shape}")
            target = np.full(shape, -1 if spec["name"] == "active_effects.parent_index" else 0, dtype=dtypes[spec["dtype"]])
            target[tuple(slice(0, n) for n in src.shape)] = src
            feed[bind["onnx_name"]] = target.reshape(bind["shape"])
        feed[m.inputs[89]["onnx_name"]] = self.hidden
        feed[m.inputs[90]["onnx_name"]] = self.cell
        feed[m.inputs[91]["onnx_name"]] = np.array([1 if self.first else 0], np.uint8)
        gate, count, index, uid, cell_target, delay, hidden, cell = m.session.run(m.outputs, feed)
        self.hidden, self.cell = hidden.astype(np.float32).reshape(1, 512), cell.astype(np.float32).reshape(1, 512)
        self.first = False
        return {"gate": int(gate.reshape(-1)[0]), "micro_action_count": int(count.reshape(-1)[0]),
                "candidate_index": index.reshape(-1).tolist(), "candidate_uid": uid.reshape(-1).tolist(),
                "target_cell": cell_target.reshape(-1).tolist(), "delay_offset_bin": delay.reshape(-1).tolist()}

    def _decode(self, decision, batch, observation):
        arrays = {name: _TZ.torch.tensor([decision[name]], dtype=_TZ.torch.long)
                  for name in ("gate", "micro_action_count", "candidate_index", "candidate_uid", "target_cell",
                               "delay_offset_bin")}
        sequence = ActionSequenceV4(**arrays)
        t = self.tensorizer
        decoded = decode_action_sequence_v4(sequence, batch.candidates, row=0, observation=observation, catalog=t.catalog,
                                            deck=t.deck, card_costs=t.card_costs,
                                            ability_id_by_vocab_id=t.ability_id_by_vocab_id, config=t.config,
                                            base_latency_ticks=1)
        t.record_action(sequence, batch)
        return decoded

    def _to_action(self, decoded, d, mask):
        taken = None
        for a in decoded.actions:
            kind = getattr(a.kind, "value", a.kind)
            if kind not in ("play_card", "activate_ability"):
                continue
            if taken is not None:
                self.stats["dropped_second"] += 1
                continue
            taken = a
        if taken is None:
            return 0
        kind = getattr(taken.kind, "value", taken.kind)
        if kind == "activate_ability":
            for ab in d["players"][self.seat]["ability_runtime_states"]:
                if ab["source_entity"] == taken.source_entity:
                    action = self.s.first_ability + ab["attributes"]["crforge_slot"]
                    if mask[action]:
                        self.stats["abilities"] += 1
                        return int(action)
            self.stats["off_mask"] += 1
            return 0
        slot = int(taken.hand_slot)
        gx, gy = (int(v) for v in taken.target_grid)
        entry = d["action_mask"]["placement_masks"].get(str(slot))
        if entry is None or not entry["row_major"][gy][gx]:
            self.stats["off_mask"] += 1
            return 0
        fp = entry.get("footprint_width_tiles")
        even = fp is not None and int(fp) % 2 == 0
        action = self.tr.action_of(slot, gx, gy, even)
        if action is None or not mask[action]:
            self.stats["no_tile"] += 1
            return 0
        self.stats["plays"] += 1
        if entry["visible_card_id"] != entry["effective_card_id"]:
            self.stats["mirror_plays"] = self.stats.get("mirror_plays", 0) + 1
        return int(action)
