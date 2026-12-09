"""Buttercup (beeahk/buttercup-clash-royale-ai-model, buttercup-e8.pt) on crforge: the TowerBench adapter.

Buttercup by B)  (the model's licence requires this credit wherever the bot is shown)

The model reads its own dictionaries (``battle_observation_v2`` filled by ``buttercup_format_v2.fill_battle``, a
``causal_spatial_context`` history, an ``arena_evidence`` block), tensorized by its own ``fast_tensorizer``. This
adapter builds those dictionaries from one crforge seat's observation (header + entity rows, the seat's fair view)
and calls the author's code for everything it publishes: ``public_state`` / ``fill_battle`` (trackers, clock, own
fields, opponent block, entity annotation), ``deployment_context`` (history), ``gate_inputs`` (HUD, pressure), the
tensorizer, ``collate`` and the v3 network. It only translates; it adds no game logic.

What the adapter supplies, and where the author's code has no rule, what it chose (all declared in NOTES.md):

- the live-caller overrides ``fill_battle`` takes (``hand_override``, ``next_override``, ``elixir_override``,
  ``legal_override``): the hand, Next and elixir the seat's screen shows (a card whose play is waiting has left the
  hand on the screen, its place taken from the queue; elixir less the cost of waiting plays), and a card's legality
  from crforge's mask;
- the author's own-card aliases (``unit_facts.MODEL_CARD_ALIASES``) on the own deck, hand and own plays, and
  ``trained_form`` on every unit name, as the author's live code does;
- the training recipe's shape where the metadata or the weights fix it: no effects, no projectiles, no unit
  extras (shield, radius, deploy, stun, knockback, status) - the checkpoint's ``field_dropout`` keeps 0 of each and
  their weights are untouched by training; arena evidence ``estimated`` with confidence 0 and age
  ``arena_lag_ms`` (150); history watermark ``history_lag_ms`` (100) before the decision;
- the event times: own plays at the tick they were given; enemy plays back-dated to their give tick (the run tick,
  which the screen shows, less crforge's fixed 20-tick delay), entered once the screen shows the card, with the
  point once the screen shows it; enemy champion abilities from the champion row's ``ability_ticks``;
- the frame (``FRAME``), settled empirically (NOTES.md);
- the decoding: the author's ``spatial_outcome_policy.choose`` order (sample the gate, then a card among the
  legal hand cards, then a tile among the card's legal tiles), at the checkpoint's temperature 1, with the seat's
  own random generator. ``decoding="greedy"`` (a TowerBench test setting, NOT the author's) still samples the gate
  but takes the card and the tile by argmax;
- the decision interval (``interval_ticks``): the model is called on ticks that are multiples of it, and the adapter
  answers the wait on the others.
"""
from __future__ import annotations

import hashlib
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
UPSTREAM = Path(os.environ.get("BUTTERCUP_HOME", HERE / "upstream")).resolve()
CHECKPOINT_SHA256 = "59d9221f90a27f2e9ba860c8e954569c8e239b1f844aafd80478416a292de770"
SOURCE_SHA = "9f10574dbd96820d0ca9d1f86f1f77ccff410122"   # HF repo commit the files were taken from
ADAPTER_VERSION = "0.1.0"

PLAY_DELAY_TICKS = 20     # crforge's fixed command delay (checked against the schema by the runner)
HISTORY_LAG_MS = 100      # checkpoint metadata shard_options.history_lag_ms
ARENA_LAG_MS = 150        # checkpoint metadata shard_options.arena_lag_ms
CAP = 100000              # 10 elixir in crforge's ten-thousandths
FRAMES = {                # model frame from the seat frame: (flip y, mirror x)
    "seat": (False, False), "flip_y": (True, False), "mirror_x": (False, True), "rot180": (True, True)}
FRAME = os.environ.get("BUTTERCUP_FRAME", "flip_y")   # settled on human replays: NOTES.md


def _import_upstream():
    """The author's packages ``live_bot`` and ``scripts`` from UPSTREAM (appended to sys.path, then checked)."""
    p = str(UPSTREAM)
    if p not in sys.path:
        sys.path.append(p)
    import live_bot
    import scripts
    for mod in (live_bot, scripts):
        if Path(mod.__file__).resolve().parent.parent != UPSTREAM:
            raise RuntimeError(f"{mod.__name__} resolves to {mod.__file__}, not the Buttercup download")


def load_model(path: str | Path | None = None, threads: int = 1, check_sha: bool = True):
    """Buttercup e8, loaded with weights_only=True. Its pickle references only torch._utils._rebuild_tensor_v2,
    torch.FloatStorage and collections.OrderedDict (pickletools, NOTES.md), all on torch's default allowlist."""
    import torch
    torch.set_num_threads(int(threads))
    _import_upstream()
    from live_bot.buttercup_model_v3 import from_payload_v3
    path = Path(path or UPSTREAM / "buttercup-e8.pt")
    if check_sha:
        h = hashlib.sha256(path.read_bytes()).hexdigest()
        if h != CHECKPOINT_SHA256:
            raise ValueError(f"checkpoint sha256 {h} != {CHECKPOINT_SHA256}")
    payload = torch.load(path, map_location="cpu", weights_only=True)
    model = from_payload_v3(payload).eval()
    return model, payload


class Layout:
    """Indices of a crforge seat observation (schema version 4), from the metadata's ``schema`` block."""

    def __init__(self, schema: dict, vocabulary: list[str]):
        self.header_ints = int(schema["header_ints"])
        self.entity_ints = int(schema["entity_ints"])
        self.first_ability = int(schema["first_ability"])
        self.h: dict[str, tuple[int, ...]] = {}
        for i, f in enumerate(schema["header_fields"]):
            if f != "reserved":
                self.h[f] = (*self.h.get(f, ()), i)
        self.e = {f: i for i, f in enumerate(schema["entity_fields"]) if f != "reserved"}
        self.flag = {f: 1 << b for b, f in enumerate(schema["flag_names"])}
        self.play_flag = {f: 1 << b for b, f in enumerate(schema["play_flag_names"])}
        self.play_kind = {f: c for c, f in enumerate(schema["play_kind_names"])}
        self.vocab = list(vocabulary)

    def one(self, header, name):
        return int(header[self.h[name][0]])

    def many(self, header, name):
        return [int(header[i]) for i in self.h[name]]

    def name(self, vid):
        return self.vocab[vid] if 0 <= vid < len(self.vocab) else None

    @staticmethod
    def from_vector(v):
        return Layout(v.metadata["schema"], list(v.vocabulary))


class Static:
    """What every seat shares: the model, the tensorizer, the author's tables, the frame."""

    def __init__(self, layout: Layout, model=None, frame: str = FRAME, threads: int = 1, aliases: bool = True):
        if model is None:
            model, payload = load_model(threads=threads)
        else:
            _import_upstream()
            payload = None
        from live_bot.spatial_decision_policy_v2 import fast_tensorizer
        from live_bot.unit_facts import MODEL_CARD_ALIASES, catalog
        self.L = layout
        self.model = model
        self.tensorizer = fast_tensorizer(model.spatial.spec)
        self.aliases = dict(MODEL_CARD_ALIASES) if aliases else {}
        self.facts = catalog()
        self.frame = frame
        self.flip_y, self.mirror_x = FRAMES[frame]
        # crforge tile index (row*18+col, seat frame) of each model tile index, and back
        r, c = np.divmod(np.arange(576), 18)
        mr = 31 - r if self.flip_y else r
        mc = 17 - c if self.mirror_x else c
        self.model_of_seat_tile = (mr * 18 + mc).astype(np.int64)
        self.seat_of_model_tile = np.empty(576, np.int64)
        self.seat_of_model_tile[self.model_of_seat_tile] = np.arange(576)

    def point(self, x: float, y: float) -> tuple[float, float]:
        """A seat-frame point (game units) in the model's source units (0..18000, 0..32000)."""
        if self.mirror_x:
            x = 18000 - x
        if self.flip_y:
            y = 32000 - y
        return float(min(18000, max(0, x))), float(min(32000, max(0, y)))


class SeatAdapter:
    """One seat of one battle. ``act(header, entities, mask, rng)`` gives the crforge action for this decision.

    Call it at every crforge decision (every 5 ticks): it folds each view into its memory, and calls the model on
    ticks that are multiples of ``interval_ticks``."""

    name = "buttercup-e8"
    version = ADAPTER_VERSION

    def __init__(self, static: Static, interval_ticks: int = 10, keep_inputs: bool = False, decoding: str = "sample"):
        if decoding not in ("sample", "greedy"):
            raise ValueError(f"decoding {decoding!r}: sample or greedy")
        self.S = static
        self.interval = int(interval_ticks)
        self.pick = _draw if decoding == "sample" else _argmax
        self.keep_inputs = keep_inputs
        self.events: list[dict] = []          # public plays both sides, model frame, causal
        self.enemy: dict[int, dict] = {}      # enemy play number -> event (shared object with self.events)
        self.enemy_ability_runs: dict[int, int] = {}
        self.last_action = 0
        self.last_tick = -1
        self.last_given = None                # (tick, kind, card, point) of the action given at the last decision
        self.deck_names = None
        self.stats = {"decisions": 0, "model_calls": 0, "plays": 0, "abilities": 0, "given_plays": 0,
                      "given_abilities": 0, "leak_elixir": 0.0, "ticks": 0, "p_play_sum": 0.0,
                      "no_legal": 0, "unknown_units": 0}
        self.last_input = None
        self.model_ms: list[float] = []       # build + forward + sampling, per model call

    # ------------------------------------------------------------------ memory
    def _own_name(self, card):
        return self.S.aliases.get(card, card) if card is not None else None

    def observe(self, header, ents):
        """Fold this view into the memory (every decision, before deciding)."""
        L = self.S.L
        tick = L.one(header, "tick")
        if tick < self.last_tick:
            raise RuntimeError("a new episode on a used seat adapter")
        # own play / ability given at the last decision: given if the engine did not refuse it
        if self.last_given is not None:
            t0, kind, card, pt = self.last_given
            if L.one(header, "last_refusal") == 0:
                self.events.append({"elapsed_ms": t0 * 50, "owner": "self", "kind": kind, "card": card,
                                    "position_source_units": pt})
                self.stats["given_plays" if kind == "play_card" else "given_abilities"] += 1
            self.last_given = None
        # enemy plays: rows newest first; play number count - k
        count = L.one(header, "enemy_play_count")
        cards, forms = L.many(header, "enemy_play_card"), L.many(header, "enemy_play_form")
        ticks, flags = L.many(header, "enemy_play_ticks"), L.many(header, "enemy_play_flags")
        xs, ys = L.many(header, "enemy_play_x"), L.many(header, "enemy_play_y")
        for k in range(min(len(cards), count)):
            num = count - k
            fl = flags[k]
            ev = self.enemy.get(num)
            if ev is None:
                if not fl & L.play_flag["card_shown"] or cards[k] < 0:
                    continue          # a tunnel before its unit comes up: neither card nor point shown
                run = tick - ticks[k]
                ev = {"elapsed_ms": max(0, (run - PLAY_DELAY_TICKS) * 50), "owner": "opponent", "kind": "play_card",
                      "card": L.name(cards[k]), "form_at_play": forms[k] if forms[k] >= 0 else None,
                      "position_source_units": None}
                self.enemy[num] = ev
                self.events.append(ev)
            if ev["position_source_units"] is None and fl & L.play_flag["point_shown"] and xs[k] >= 0:
                x, y = self.S.point(xs[k], ys[k])
                ev["position_source_units"] = {"x": x, "y": y}
        # enemy champion abilities: shown on the champion's row (ticks since it last ran)
        E = L.e
        for row in ents:
            if row[E["side"]] != 1 or row[E["kind"]] != 1 or row[E["ability_ticks"]] < 0:
                continue
            ran = tick - int(row[E["ability_ticks"]])
            eid = int(row[E["id"]])
            if self.enemy_ability_runs.get(eid) != ran:
                self.enemy_ability_runs[eid] = ran
                nm = L.name(int(row[E["row"]]))
                self.events.append({"elapsed_ms": max(0, (ran - PLAY_DELAY_TICKS) * 50), "owner": "opponent",
                                    "kind": "activate_ability", "card": nm if nm in self.S.facts["costs"] else None,
                                    "position_source_units": None})
        self.events.sort(key=lambda e: e["elapsed_ms"])
        # leak: elixir regenerated while at the cap, over the next 5 ticks (a running battle only)
        if L.one(header, "result") == 0:
            if L.one(header, "elixir") >= CAP:
                self.stats["leak_elixir"] += 5 * 50 * 10.0 / max(1, L.one(header, "full_bar_ms"))
            self.stats["ticks"] = tick
        self.last_tick = tick

    # ------------------------------------------------------------------ the model's input
    def build(self, header, ents, mask):
        """The model's input dict (actor_input shape), the filled battle, and the sorted hand's crforge slots."""
        from live_bot.buttercup_format_v2 import fill_battle, public_state
        from live_bot.causal_spatial_context import deployment_context
        from live_bot.spatial_decision_policy import SCHEMA
        from live_bot.unit_facts import trained_form
        S, L = self.S, self.S.L
        tick = L.one(header, "tick")
        at = tick * 50
        watermark = max(0, at - HISTORY_LAG_MS)
        deck_ids = L.many(header, "deck")
        slots = L.many(header, "deck_slot")
        deck = [{"card": self._own_name(L.name(c)), "form": int(f) if f in (0, 1, 2) else 3}
                for c, f in zip(deck_ids, slots)]
        own_forms = {d["card"]: d["form"] for d in deck}
        # the hand the seat's screen shows: a waiting play's card has left it; queue cards fill its place
        hand = L.many(header, "hand_card")
        pending = L.many(header, "hand_pending")
        queue = [q for q in L.many(header, "queue") if q >= 0]
        qi = 0
        screen, crforge_slot = [], {}
        open_slot = mask[1:L.first_ability].reshape(4, 576).any(1)
        legal = {}
        for s in range(4):
            if hand[s] >= 0 and not pending[s]:
                nm = self._own_name(L.name(hand[s]))
                screen.append(nm)
                crforge_slot[nm] = s
                legal[nm] = bool(open_slot[s])
            else:
                nm = self._own_name(L.name(queue[qi])) if qi < len(queue) else None
                qi += 1
                screen.append(nm)
                legal[nm] = False
        nxt = self._own_name(L.name(queue[qi])) if qi < len(queue) else None
        elixir = max(0, L.one(header, "elixir") - L.one(header, "elixir_reserved")) / 10000.0
        # entities: characters and towers standing, extras unknown (the training recipe), model frame
        E = L.e
        entities = []
        for row in ents:
            kind = int(row[E["kind"]])
            if kind not in (1, 2) or not int(row[E["flags"]]) & L.flag["alive"] or int(row[E["side"]]) not in (0, 1):
                continue
            nm = L.name(int(row[E["row"]]))
            if nm is not None:
                nm = trained_form(nm)
                if nm is None:
                    continue
            x, y = S.point(int(row[E["x"]]), int(row[E["y"]]))
            hp, mhp, lvl = int(row[E["hp"]]), int(row[E["max_hp"]]), int(row[E["level"]])
            entities.append({"type": nm, "x": x / 18000, "y": y / 32000,
                             "owner": "self" if int(row[E["side"]]) == 0 else "opponent",
                             "hp": hp if hp >= 0 else None, "max_hp": mhp if mhp > 0 else None,
                             "shield": None, "flying": None, "radius": None, "deploy_ms": None, "stun_ms": None,
                             "knockback_ms": None, "status_flags": None, "level": lvl if lvl > 0 else None,
                             "kind": None})
        events = [dict(e) for e in self.events if e["elapsed_ms"] < at]
        battle = {"schema": "battle_observation_v2", "action_schema": "battle_action_v2", "elapsed_ms": at,
                  "own": {"deck": [dict(d) for d in deck], "hand": [], "next_card": None, "elixir": None,
                          "cycle": None, "cycle_known": False, "evolutions": None, "abilities": None},
                  "opponent": {"deck": [None] * 8, "hand": None, "cycle": None, "elixir": None},
                  "public": {"clock_ms_remaining": None, "phase": "battle", "elixir_rate": None,
                             "entities": entities, "effects": None, "projectiles": None, "plays": None},
                  "legal": {"wait": True, "positions": None, "abilities": []}}
        state = public_state(events, own_deck=[d["card"] for d in deck], own_forms=own_forms, at_ms=at,
                             opponent_until_ms=watermark)
        hand_known = all(c is not None for c in screen) and nxt is not None and len(set(screen)) == 4
        filled = fill_battle(battle, state, elixir_override=elixir, legal_override=legal,
                             hand_override=screen if hand_known else None,
                             next_override=nxt if hand_known else None)
        rows = filled["own"]["hand"]
        positions = np.zeros((4, 576), bool)
        slot_of_row = [-1] * 4
        for i, r in enumerate(rows):
            s = crforge_slot.get(r["card"]) if r["card"] is not None else None
            if s is not None and r["legal"]:
                seat_open = mask[1 + s * 576: 1 + (s + 1) * 576].astype(bool)
                positions[i, S.model_of_seat_tile[np.flatnonzero(seat_open)]] = True
                slot_of_row[i] = s
        filled["legal"]["positions"] = positions.tolist()
        context = deployment_context(events, decision_ms=at, observed_until_ms=watermark,
                                     history_status="recorded_prefix", own_deck=deck, actor="team")
        arena = {"status": "estimated", "age_ms": min(ARENA_LAG_MS, at), "confidence": 0.0}
        value = {"schema": SCHEMA, "history": context, "battle": filled, "arena_evidence": arena}
        return value, filled, slot_of_row, positions

    def ability_slot(self, header, filled):
        """The crforge champion slot of the deck's one hero/champion (the author's single button), or None."""
        ab = filled["own"]["abilities"]
        if not ab:
            return None
        L = self.S.L
        champs = L.many(header, "ability_champion")
        card = None
        from live_bot.buttercup_format_v2 import CHAMPIONS  # noqa: F401  (the author's champion list)
        for d in filled["own"]["deck"]:
            if d["card"] in self.S.facts["ability_costs"] and (d["form"] == 2 or d["card"] in CHAMPIONS):
                card = d["card"]
        for k, c in enumerate(champs):
            nm = L.name(c)
            if nm is not None and card is not None and (nm == card or nm.startswith(card)):
                return k
        return None

    # ------------------------------------------------------------------ the decision
    def forward(self, value, filled, positions, ability_ok):
        import torch
        from live_bot.recurrent_policy_v2 import collate
        from live_bot.spatial_decision_policy_v2 import gate_inputs
        S = self.S
        enc = S.tensorizer.encode(value)
        batch = collate([enc])
        g = gate_inputs(filled)
        with torch.inference_mode():
            state = S.model.spatial(batch)["decision_state"]
            gate = S.model.timing_from_state(state, torch.as_tensor(g["hud"])[None], batch["positions"],
                                             torch.as_tensor(g["public_timing"])[None],
                                             torch.tensor([bool(g["ability_legal"]) and ability_ok]))
            cards = S.model.spatial.card_logits(state, batch["hand_ids"])
        return enc, batch, state, gate[0].double().numpy(), cards[0].double().numpy()

    def tiles(self, state, batch, i):
        import torch
        with torch.inference_mode():
            return self.S.model.spatial.placement_logits(state, batch["hand_ids"][:, i])[0].double().numpy()

    def act(self, header, ents, mask, rng) -> int:
        L = self.S.L
        self.observe(header, ents)
        tick = L.one(header, "tick")
        self.stats["decisions"] += 1
        if tick % self.interval:
            return 0
        mask = np.asarray(mask).astype(bool)
        any_play = mask[1:L.first_ability].any()
        any_ability = mask[L.first_ability:].any()
        if not any_play and not any_ability:
            self.stats["no_legal"] += 1      # the gate can only wait: nothing to ask the model
            return 0
        t_call = time.perf_counter()
        try:
            return self._decide(header, ents, mask, rng, tick)
        finally:
            self.model_ms.append((time.perf_counter() - t_call) * 1000.0)

    def _decide(self, header, ents, mask, rng, tick) -> int:
        L = self.S.L
        value, filled, slot_of_row, positions = self.build(header, ents, mask)
        k_ab = self.ability_slot(header, filled)
        ability_ok = k_ab is not None and bool(mask[L.first_ability + k_ab])
        enc, batch, state, gate, cards = self.forward(value, filled, positions, ability_ok)
        if self.keep_inputs:
            self.last_input = enc
        self.stats["model_calls"] += 1
        pg = _softmax(gate)
        self.stats["p_play_sum"] += float(pg[1])
        choice = _draw(pg, rng)
        if choice == 1:
            legal_rows = positions.any(1)
            c = self.pick(_softmax(np.where(legal_rows, cards, -np.inf)), rng)
            t = self.pick(_softmax(np.where(positions[c], self.tiles(state, batch, c), -np.inf)), rng)
            seat_tile = int(self.S.seat_of_model_tile[t])
            s = slot_of_row[c]
            name = filled["own"]["hand"][c]["card"]
            r, col = divmod(seat_tile, 18)
            x, y = self.S.point(col * 1000 + 500, r * 1000 + 500)
            self.last_given = (tick, "play_card", name, {"x": x, "y": y})
            self.stats["plays"] += 1
            return 1 + s * 576 + seat_tile
        if choice == 2:
            card = next((d["card"] for d in filled["own"]["deck"] if d["card"] in self.S.facts["ability_costs"]
                         and (d["form"] == 2 or d["card"] in _champions())), None)
            self.last_given = (tick, "activate_ability", card, None)
            self.stats["abilities"] += 1
            return L.first_ability + k_ab
        return 0


def _champions():
    from live_bot.buttercup_format_v2 import CHAMPIONS
    return CHAMPIONS


def _softmax(z):
    z = np.asarray(z, np.float64)
    m = np.max(z[np.isfinite(z)]) if np.isfinite(z).any() else 0.0
    p = np.where(np.isfinite(z), np.exp(np.clip(z - m, -745, 0)), 0.0)
    p[z < -1e8] = 0.0                 # the model's own -1e9 masks
    return p / p.sum()


def _draw(p, rng) -> int:
    """One index from probabilities p with one uniform of the seat's generator (inverse CDF)."""
    cdf = np.cumsum(p)
    u = rng.random() * cdf[-1]
    return int(min(np.searchsorted(cdf, u, side="right"), len(p) - 1))


def _argmax(p, rng=None) -> int:
    """The most likely index (first on ties); draws nothing from the generator."""
    return int(np.argmax(p))


def split_obs(obs, layout: Layout):
    """A crforge seat observation (7,024 ints) as header and the written entity rows."""
    h = obs[:layout.header_ints]
    n = int(h[layout.h["entity_count"][0]])
    ents = obs[layout.header_ints:].reshape(-1, layout.entity_ints)[:n]
    return h, ents
