"""RoyaleFish B-general-v275 as a crforge seat player.

Each decision (crforge steps 5 ticks, the V4 decision period):

    crforge seat observation + mask
      -> SeatTranslator (ObservationV1, fair view; copied from adapters/firstlight)
      -> RoyaleFish's V4 framework: tensorizer on data_16635, the torch model with its LSTM state,
         sampled with the checkpoint's own behaviour temperatures (gate 0.3, action 1, continue 1),
         as RoyaleFish's ever_server plays its B models (sample_for_ppo_rollout)
      -> V4 decoder (PolicySessionV4.decide, which also feeds the chosen action back to the tensorizer)
      -> the first play or ability of the decoded sequence -> one crforge action

As in RoyaleFish's own collector the model is asked every decision from the first frame; there are no
forced plays. A play off crforge's mask becomes a wait (RoyaleFish's ``_legal_play`` drops it too). The
second micro-action and the delay offset are dropped: crforge takes one action a decision and runs every
play 20 ticks later.
"""
from __future__ import annotations

import hashlib
import os
import time

from . import runtime as RT
from .translate import SeatTranslator, maps

import torch  # noqa: E402
from rf_native_runner.contracts import EpisodeConfigV1, ObservationV1  # noqa: E402
from rf_native_runner.training.v4.factory import build_episode_tensorizer_v4, production_semantic_bundle  # noqa: E402
from rf_native_runner.training.v4.policy_session import PolicySessionV4, load_policy_v4  # noqa: E402

_POLICY = {}
COMMAND_DELAY = 20   # ladder rule: every command runs 20 ticks after it is given


def policy(device="cpu", threads=1):
    """The loaded checkpoint, one per process and device (torch threads capped)."""
    key = (str(device), threads)
    if key not in _POLICY:
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:   # already set, or parallel work already ran in this process
            pass
        sha = hashlib.sha256(RT.CKPT.read_bytes()).hexdigest()
        if sha != RT.CKPT_SHA256:
            raise ValueError(f"checkpoint hash {sha} differs from the adapter's pin")
        loaded = load_policy_v4(RT.CKPT, device=torch.device(device))
        _POLICY[key] = loaded
    return _POLICY[key]


class RoyaleFishV4Bot:
    """One seat of one crforge battle."""

    version = "0.2.0"

    def __init__(self, vector, seat, decks, slots, episode_id="crforge", seed=0, device="cpu", threads=1):
        self.seat = seat
        self.s = vector.schema
        voc = vector.metadata["vocabulary"]
        self.tr = SeatTranslator(self.s, voc["names"], voc["buff_names"], seat, decks, slots, episode_id)
        m = maps()
        ids = [tuple(m["deck_card"][n] for n in decks[o]) for o in (0, 1)]
        forms = [tuple(int(f) & 3 for f in slots[o]) for o in (0, 1)]
        # A hero form RoyaleFish's 16.635 catalogue has no ability contract for (its catalogue lacks
        # ElectroWizardHero_Ability) is given to the tensorizer as the plain card: fallback, counted.
        bundle = production_semantic_bundle()
        dropped = 0
        for o in (0, 1):
            fo = list(forms[o])
            for k, cid in enumerate(ids[o]):
                spec = bundle.card_specs.get(cid)
                if fo[k] & 2 and (spec is None or len(spec.ability_ids) != 1
                                  or spec.ability_ids[0] not in bundle.ability_specs):
                    fo[k] &= ~2
                    dropped += 1
            forms[o] = tuple(fo)
        episode = EpisodeConfigV1(ruleset_id="crforge-16635", deck0=ids[0], deck1=ids[1], seed=0,
                                  tags={"deck0_form_availability": forms[0], "deck1_form_availability": forms[1]})
        tensorizer = build_episode_tensorizer_v4(episode, actor_owner=seat)
        tensorizer.reject_unknown_public_semantics = False
        self.loaded = policy(device, threads)
        self.session = PolicySessionV4(self.loaded.model, tensorizer, device=device, sample=True)
        self.seed = int(seed)
        self.started = False
        self.issued = []             # (card id, hand slot, V4 cell, tick) of plays this bot gave
        self.issued_abilities = []   # (ability id, source entity, tick)
        self.stats = {"decisions": 0, "plays": 0, "abilities": 0, "off_mask": 0, "no_tile": 0, "dropped_second": 0,
                      "errors": 0, "last_error": None, "infer_ms": 0.0, "translate_ms": 0.0,
                      "hero_form_dropped": dropped}

    # ---- one decision
    def act(self, obs, mask):
        t0 = time.perf_counter()
        for name in ("last_refusal", "last_run_refusal", "last_ability_run_refusal"):
            code = int(obs[self.s.header[name][0]])
            if code:
                k = f"{name}:{self.s.refusals.get(code, code)}"
                self.stats[k] = self.stats.get(k, 0) + 1
        d = self.tr.observe(obs, mask)
        self.stats["translate_ms"] += (time.perf_counter() - t0) * 1000
        try:
            return self._decide(d, mask)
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
                action = self._decide(d, mask)
                self.stats["ability_fallback"] = self.stats.get("ability_fallback", 0) + 1
                return action
            except Exception as error2:
                self.stats["last_error"] = f"{type(error2).__name__}: {error2}"[:400]
                self.stats["waited_on_error"] = self.stats.get("waited_on_error", 0) + 1
                return 0

    def _pending(self, tick):
        """The actor's own commands given and not yet run (the yes-delay inputs, card features 16-20).
        Card plays come from crforge's own pending rows (still waiting, not refused); each is matched to
        the play this bot gave (hand slot and V4 cell). An ability is pending for COMMAND_DELAY ticks."""
        out = []
        issued = list(self.issued)
        for card, x, y, t in self.tr.own_pending:
            cid = self.tr.card_of_vocab(card)
            if cid is None:
                continue
            match = next((r for r in issued if r[0] == cid), None)
            if match is not None:
                issued.remove(match)
                slot, grid = match[1], match[2]
            else:
                ax, ay = self.tr.absolute(x, y)
                slot, grid = 0, (min(17, max(0, int(ax // 1000))), min(31, max(0, int(ay // 1000))))
            out.append({"action": {"owner": self.seat, "kind": "play_card", "hand_slot": slot, "card_id": int(cid),
                                   "target_kind": "grid", "target_grid": list(grid), "version": "action.v1"},
                        "requested_tick": int(tick), "expected_execution_tick": int(tick) + max(0, int(t))})
        self.issued = [r for r in self.issued if tick - r[3] < 60]   # forget plays crforge never queued
        for ability_id, source, at in self.issued_abilities:
            if tick < at + COMMAND_DELAY:
                out.append({"action": {"owner": self.seat, "kind": "activate_ability", "ability_id": ability_id,
                                       "source_entity": source, "version": "action.v1"},
                            "requested_tick": int(at), "expected_execution_tick": int(at) + COMMAND_DELAY})
        self.issued_abilities = [a for a in self.issued_abilities if tick < a[2] + COMMAND_DELAY]
        return out

    def _decide(self, d, mask):
        d["pending_actions"] = self._pending(d["tick"])
        observation = ObservationV1.from_mapping(d)
        if not self.started:
            e = d["players"][self.seat]["elixir_exact"]   # both sides start equal (the game mode's start)
            self.session.start_episode(observation, initial_elixir={0: e, 1: e})
            self.started = True
        if d["terminal"]["ended"]:
            return 0
        # Sampling: the process-wide torch generator, reseeded per seat and decision (reproducible per game).
        torch.manual_seed((self.seed * 1_000_003 + self.stats["decisions"]) % (1 << 62))
        decision = self.session.decide(observation)
        self.stats["infer_ms"] += decision.inference_ms
        self.stats["decisions"] += 1
        return self._to_action(decision.decoded, d, mask)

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
                        self.issued_abilities.append((ab["ability_id"], taken.source_entity, int(d["tick"])))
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
        self.issued.append((int(entry["effective_card_id"]), slot, (gx, gy), int(d["tick"])))
        if entry["visible_card_id"] != entry["effective_card_id"]:
            self.stats["mirror_plays"] = self.stats.get("mirror_plays", 0) + 1
        return int(action)
