"""FirstLight's Everlight model (``yes-delay`` branch) as a crforge seat player.

Each decision (crforge steps 5 ticks, FirstLight's own decision period):

    crforge seat observation + mask
      -> General's SeatTranslator (ObservationV1, fair view; unchanged) + the seat's own in-flight commands
      -> Everlight's V4 tensorizer (yes-delay: 21 card runtime features, own pending commands in 16-20)
      -> the Everlight model in PyTorch with its LSTM state (deterministic ``act``, delay policy ``earliest``)
      -> Everlight's V4 decoder (yes-delay)
      -> the first play or ability of the decoded sequence -> one crforge action

As for General, the model is first asked at tick 90 (FirstLight's warm-up); earlier frames are only
tensorized. The decoded delay offset and any second micro-action are dropped: crforge takes one action a
decision and runs every play 20 ticks later, which is the delay Everlight was trained with.
"""
from __future__ import annotations

import time

from fl_crforge.translate import SeatTranslator, base_card, maps

from . import runtime as RT

import torch  # noqa: E402
from native_runner_ev.contracts import ACTION_VERSION, EpisodeConfigV1, ObservationV1  # noqa: E402
from native_runner_ev.training.v4.decoding import decode_action_sequence_v4  # noqa: E402
from native_runner_ev.training.v4.factory import build_episode_tensorizer_v4  # noqa: E402

FIRST_DECISION_TICK = 90
PLAY_DELAY_TICKS = 20


class EverlightBot:
    """One seat of one crforge battle."""

    def __init__(self, vector, seat, decks, slots, episode_id="crforge", threads=1, device="cpu",
                 decoding="argmax", seed=0):
        """decoding: "argmax" (the model's deterministic act, FirstLight's evaluation default) or "sample"
        (sample_for_ppo_rollout at the checkpoint's own PPO temperatures, as the model was trained; torch's
        generator is reseeded from ``seed`` at every decision, so a game repeats)."""
        if decoding not in ("argmax", "sample"):
            raise ValueError(f"decoding {decoding!r}: argmax or sample")
        self.decoding = decoding
        self.seed = int(seed)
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
        self.device = device
        self.model = RT.load_model(threads, device)
        self.state = self.model.initial_state(1, device=device)
        self.first = True
        self.started = False
        self.sent = []          # own plays given to crforge: (tick, base card, (gx, gy), hand slot)
        self.stats = {"decisions": 0, "plays": 0, "abilities": 0, "off_mask": 0, "no_tile": 0, "dropped_second": 0,
                      "errors": 0, "last_error": None, "pending_cards_shown": 0, "pending_abilities_shown": 0,
                      "infer_ms": 0.0, "translate_ms": 0.0}

    # ---- own in-flight commands (Everlight's card features 16-20)
    def _pending(self, obs, d):
        tick = d["tick"]
        out = []
        unused = list(self.sent)
        for card, x, y, t in self.tr.own_pending:
            cid = self.tr.card_of_vocab(card)
            if cid is None:
                continue
            cid = int(base_card(cid))
            match = next((s for s in unused if s[1] == cid), None)
            if match is not None:
                unused.remove(match)
                grid, slot = match[2], match[3]
            else:   # not ours to place exactly: the row's landing point
                ax, ay = self.tr.absolute(x, y)
                grid, slot = (min(17, max(0, int(ax // 1000))), min(31, max(0, int(ay // 1000)))), 0
                self.stats["pending_from_row"] = self.stats.get("pending_from_row", 0) + 1
            run = tick + max(0, int(t))
            out.append({"action": {"version": ACTION_VERSION, "owner": self.seat, "kind": "play_card", "hand_slot": slot,
                                   "card_id": cid, "target_kind": "grid", "target_grid": list(grid)},
                        "requested_tick": max(0, min(tick, run - PLAY_DELAY_TICKS)),
                        "expected_execution_tick": run})
            self.stats["pending_cards_shown"] += 1
        self.sent = [s for s in self.sent if s not in unused]   # unmatched once seen: it ran (or was refused)
        abilities = {a["attributes"]["crforge_slot"]: a for a in d["players"][self.seat].get("ability_runtime_states", [])}
        for k in range(self.s.ability_slots):
            left = self.tr.h(obs, "ability_command_ticks", k)
            a = abilities.get(k)
            if left <= 0 or a is None or a["source_entity"] is None:
                continue
            out.append({"action": {"version": ACTION_VERSION, "owner": self.seat, "kind": "activate_ability",
                                   "source_entity": a["source_entity"], "ability_id": a["ability_id"]},
                        "requested_tick": tick, "expected_execution_tick": tick + left})
            self.stats["pending_abilities_shown"] += 1
        return out

    # ---- one decision
    def act(self, obs, mask):
        t0 = time.perf_counter()
        for name in ("last_refusal", "last_run_refusal", "last_ability_run_refusal"):
            code = int(obs[self.s.header[name][0]])
            if code:
                key = f"{name}:{self.s.refusals.get(code, code)}"
                self.stats[key] = self.stats.get(key, 0) + 1
        d = self.tr.observe(obs, mask)
        d["pending_actions"] = self._pending(obs, d)
        try:
            return self._decide(d, mask, t0)
        except Exception as error:
            # As for General: one bad frame must not silence the bot. Retry without champion abilities, else wait.
            self.stats["errors"] += 1
            self.stats["last_error"] = f"{type(error).__name__}: {error}"[:400]
            for p in d["players"]:
                if p["owner"] == self.seat:
                    p["ability_runtime_states"] = []
            d["action_mask"]["ability_sources"] = []
            d["action_mask"]["kinds"]["activate_ability"] = False
            d["pending_actions"] = [p for p in d["pending_actions"] if p["action"]["kind"] != "activate_ability"]
            try:
                action = self._decide(d, mask, t0)
                self.stats["ability_fallback"] = self.stats.get("ability_fallback", 0) + 1
                return action
            except Exception as error2:
                self.stats["last_error"] = f"{type(error2).__name__}: {error2}"[:400]
                self.stats["waited_on_error"] = self.stats.get("waited_on_error", 0) + 1
                return 0

    @torch.inference_mode()
    def _decide(self, d, mask, t0):
        observation = ObservationV1.from_mapping(d)
        t = self.tensorizer
        if not self.started:
            e = d["players"][self.seat]["elixir_exact"]   # both sides start equal (the game mode's start)
            t.start_episode(observation, initial_elixir={0: e, 1: e})
            self.started = True
        batch = t.tensorize(observation, validate=False)
        self.stats["translate_ms"] += (time.perf_counter() - t0) * 1000
        if d["tick"] < FIRST_DECISION_TICK or d["terminal"]["ended"]:
            return 0
        t1 = time.perf_counter()
        start = torch.tensor([self.first], dtype=torch.bool, device=self.device)
        if self.decoding == "sample":
            torch.manual_seed((self.seed * 1_000_003 + self.stats["decisions"]) % (1 << 62))
            output = self.model.sample_for_ppo_rollout(batch.to_model_input(self.device), self.state,
                                                       episode_start=start, validate=False)
        else:
            output = self.model.act(batch.to_model_input(self.device), self.state, episode_start=start, validate=False)
        self.stats["infer_ms"] += (time.perf_counter() - t1) * 1000
        self.stats["decisions"] += 1
        decoded = decode_action_sequence_v4(
            output.actions, batch.candidates, row=0, observation=observation, catalog=t.catalog, deck=t.deck,
            card_costs=t.card_costs, ability_id_by_vocab_id=t.ability_id_by_vocab_id,
            horizontal_mirror=t.perspective.horizontal_mirror, hand_slot_permutation=t.perspective.hand_slot_permutation,
            config=t.config, base_latency_ticks=1, base_latency_ms=0.0, validate=False)
        t.record_action(output.actions, batch, row=0, validate=False)
        self.state = output.next_state
        self.first = False
        return self._to_action(decoded, d, mask)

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
        if int(getattr(taken, "execute_offset_ticks", 0) or 0) > 1:   # beyond the base latency of 1 tick
            self.stats["delay_offset_dropped"] = self.stats.get("delay_offset_dropped", 0) + 1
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
        card = d["players"][self.seat]["metadata"]["hand_runtime_by_slot"][str(slot)]["visible_card_id"]
        self.sent.append((d["tick"], int(base_card(card)), (gx, gy), slot))
        if entry["visible_card_id"] != entry["effective_card_id"]:
            self.stats["mirror_plays"] = self.stats.get("mirror_plays", 0) + 1
        return int(action)
