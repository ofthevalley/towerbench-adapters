"""crforge's seat observation (schema v4) -> the ObservationV1 FirstLight's V4 tensorizer reads.

One ``SeatTranslator`` per seat per battle. It reads only the seat's own observation and mask (the
fair view crforge already writes: the enemy's hand, cycle, elixir and waiting commands are not in
it) and keeps, between frames, only what a player watching the screen would remember: positions,
hit points, targets and buffs last seen, first-sight ticks, and the plays shown so far.

Frames. crforge writes every point in the seat's frame; FirstLight's observation is in the battle's
absolute frame (owner 0's king at (9000, 3000)), which is crforge's battle frame:
seat 0: x = 18000 - x', y = y';  seat 1: x = x', y = 32000 - y'.

What crforge does not show and the native observation carries is filled neutrally; NOTES.md lists
each fill. Nothing here reads hidden state, looks ahead or adds game logic.
"""
from __future__ import annotations

import math
from collections import defaultdict

from . import runtime as RT

from rf_native_runner.training.v4.factory import production_semantic_bundle  # noqa: E402
from rf_native_runner.training.v4.native_actions import HERO_FORM_TO_BASE_CARD  # noqa: E402

TICK_MS = 50
ENTITY_BASE = 1_000_000_000
MIRROR = 28000006
TOWER_KIND = {0: "king", 1: "princess_left", 2: "princess_right"}
# The native engine's idle tower target: princess -> the enemy princess in its lane, king -> the enemy right princess.
IDLE_TARGET = {0: 5, 1: 4, 2: 5, 3: 2, 4: 1, 5: 2}
TOWER_POS = {0: (9000.0, 3000.0), 1: (3500.0, 6500.0), 2: (14500.0, 6500.0),
             3: (9000.0, 29000.0), 4: (3500.0, 25500.0), 5: (14500.0, 25500.0)}
# Native ability button states (rich_telemetry_adapter._ability_phase); crforge's ability_state is the
# same ChampionController button state.
BUTTON_PHASE = {1: "unavailable", 2: "ready", 4: "ready", 6: "exhausted", 8: "cooldown", 9: "unavailable",
                10: "casting", 11: "unavailable", 12: "unavailable", 13: "unavailable"}
# Where an even-footprint building lands from a crforge tile (mask rule 2): the corner of the tile with
# the lowest coordinates of the battle's (absolute) grid. tests/test_actions.py checks it on a Tesla.
EVEN_CORNER_FRAME = "absolute"

_MAPS = None
_BUNDLE = None


def maps():
    global _MAPS, _BUNDLE
    if _MAPS is None:
        _MAPS = RT.idmaps()
        _BUNDLE = production_semantic_bundle()
        _MAPS["evo_card_base"] = {_MAPS["card"][v[2]]: int(k) for k, v in _MAPS["evolution"].items() if v[2] in _MAPS["card"]}
        _MAPS["cost"] = {int(cid): float(spec.elixir_cost) for cid, spec in _BUNDLE.card_specs.items()
                         if getattr(spec, "elixir_cost", None) is not None}
        _MAPS["kind"] = {int(cid): getattr(spec.kind, "value", spec.kind) for cid, spec in _BUNDLE.card_specs.items()}
    return _MAPS


def base_card(cid):
    if cid is None:
        return None
    cid = int(HERO_FORM_TO_BASE_CARD.get(int(cid), cid))
    return maps()["evo_card_base"].get(cid, cid)


# crforge tower rows -> the V4 tensorizer's tower troop ids (tensorizer.TOWER_TROOP_TYPE)
TOWER_TROOP = {"King_PrincessTowers": 159_000_000, "King_CannonTowers": 159_000_001,
               "King_KnifeTowers": 159_000_002, "King_ChefTowers": 159_000_004}


class SeatTranslator:
    """crforge seat observation + mask -> ObservationV1 mapping (dict), for one seat of one battle."""

    def __init__(self, schema, vocabulary, buff_names, seat, decks, slots, episode_id):
        """decks: per owner, the 8 deck card names in deck order; slots: per owner, slot flags (1 evo, 2 hero)."""
        self.m = maps()
        self.s = schema
        self.H = schema.header
        self.E = schema.entity
        self.names = list(vocabulary)
        self.buff_names = list(buff_names)
        self.seat = int(seat)
        self.enemy = 1 - self.seat
        self.decks = [[self.m["deck_card"][n] for n in decks[o]] for o in (0, 1)]
        self.slots = [list(slots[o]) for o in (0, 1)]
        self.episode_id = episode_id
        self.flag = schema.flags
        self.tower_troop = [TOWER_TROOP["King_PrincessTowers"]] * 2  # set_towers gives each seat's own

        self.prev = None
        self.first_seen = {}
        self.group_of = {}
        self.proj_source = {}
        self.card_override = {}
        self.row_of = {}
        self.revealed = {0: [], 1: []}
        self.enemy_plays_done = 0
        self.enemy_play_rows = {}     # play number -> {"emitted": bool}
        self.recent_plays = []        # (tick, owner, base card, (x, y) or None, handle)
        self.own_pending = []
        self.own_played = []          # own card ids in run order (Mirror's repeat)
        self.form_of_card = {}
        self.seq = 0
        self.base_full_bar = None
        self.stats = defaultdict(int)

    def set_towers(self, towers):
        """towers: per seat, the crforge tower row of the deck (``Game.towers``), dealt openly with the decks.
        Each princess tower then carries its seat's real tower troop id (an unknown row raises)."""
        self.tower_troop = [TOWER_TROOP[t] for t in towers]

    def _tower_troop_id(self, owner, king):
        """FirstLight's own rule (battle_env._tower_troop_id): the Royal Chef sits on the king tower and the side
        towers keep Tower Princesses; any other troop is on the side towers, and the king tower has none."""
        configured = self.tower_troop[owner]
        if configured == TOWER_TROOP["King_ChefTowers"]:
            return configured if king else TOWER_TROOP["King_PrincessTowers"]
        return None if king else configured

    # ---- small readers
    def h(self, obs, name, k=0):
        return int(obs[self.H[name][k]])

    def hv(self, obs, name):
        return [int(obs[i]) for i in self.H[name]]

    def name(self, vid):
        return self.names[vid] if 0 <= vid < len(self.names) else None

    def card_of_vocab(self, vid):
        n = self.name(vid)
        return None if n is None else self.m["deck_card"].get(n, self.m["card"].get(n))

    def absolute(self, x, y):
        return (18000.0 - x, float(y)) if self.seat == 0 else (float(x), 32000.0 - y)

    def absolute_delta(self, dx, dy):
        return (-float(dx), float(dy)) if self.seat == 0 else (float(dx), -float(dy))

    def seat_tile(self, ax, ay):
        """Absolute tile -> the seat frame's tile (col, row)."""
        return (17 - ax, ay) if self.seat == 0 else (ax, 31 - ay)

    def abs_tile(self, col, row):
        return (17 - col, row) if self.seat == 0 else (col, 31 - row)

    # ---- the frame
    def observe(self, obs, mask):
        s, E, F = self.s, self.E, self.flag
        tick = self.h(obs, "tick")
        prev = self.prev or {"tick": tick - 5, "pos": {}, "hp": {}, "tgt": {}, "ents": {}, "buffs": {}, "tower_hp": {}}
        dt = max(1, tick - prev["tick"])
        events = []

        def ev(etype, owner, entity_id=None, card_id=None, position=None, data=None, combat=None, at=None):
            events.append({"tick": int(tick if at is None else at), "event_type": etype, "owner": owner,
                           "entity_id": entity_id, "card_id": card_id,
                           "position": None if position is None else [float(position[0]), float(position[1])],
                           "visible": True, "data": data or {}, "combat": combat})

        if self.base_full_bar is None:
            self.base_full_bar = max(1, self.h(obs, "full_bar_ms"))

        self._own_plays(obs, tick, prev, ev)
        self._enemy_plays(obs, tick, prev, ev)

        rows = obs[s.header_ints:s.header_ints + self.h(obs, "entity_count") * s.entity_ints].reshape(-1, s.entity_ints)
        ids, tower_rows, unit_rows, other_rows = {}, [], [], []
        for r in rows:
            kind, side = int(r[E["kind"]]), int(r[E["side"]])
            if side not in (0, 1):
                self.stats["neutral_row"] += 1
                continue
            owner = self.seat if side == 0 else self.enemy
            if kind == 2:
                ax, ay = self.absolute(int(r[E["x"]]), int(r[E["y"]]))
                lane = 0 if abs(ax - 9000) < 2000 else (1 if ax < 9000 else 2)
                ids[int(r[E["id"]])] = 3 * owner + lane
                tower_rows.append((3 * owner + lane, owner, r))
            elif kind == 1:
                ids[int(r[E["id"]])] = ENTITY_BASE + int(r[E["id"]])
                unit_rows.append((owner, r))
            else:
                ids[int(r[E["id"]])] = ENTITY_BASE + int(r[E["id"]])
                other_rows.append((owner, r))

        def target_of(r):
            t = int(r[E["target"]])
            return ids.get(t, ENTITY_BASE + t) if t >= 0 else None

        cur = {"pos": {}, "hp": {}, "tgt": {}, "ents": {}, "buffs": {}, "tower_hp": {}}

        # towers: hit points from the header (a fallen tower reads 0), target and buffs from its row
        tower_hp = {}
        for side, owner in (("own", self.seat), ("enemy", self.enemy)):
            for lane_seat, word in ((0, "king"), (1, "left"), (2, "right")):
                # left and right as the seat sees them: seat 0's left is the absolute right
                lane = lane_seat if lane_seat == 0 or self.seat == 1 else 3 - lane_seat
                tower_hp[3 * owner + lane] = (float(self.h(obs, f"{side}_{word}_hp")),
                                              float(self.h(obs, f"{side}_{word}_max_hp")))
        row_of_tower = {tid: (owner, r) for tid, owner, r in tower_rows}
        towers = []
        for tid in range(6):
            owner = tid // 3
            hp, mhp = tower_hp[tid]
            r = row_of_tower.get(tid, (owner, None))[1]
            tgt = target_of(r) if r is not None else None
            visible_target = None
            if r is not None and hp > 0:
                # native: a tower that never swung reports no target (idle); after a swing, its lane's default
                visible_target = tgt if tgt is not None else (None if int(r[E["attack_ms"]]) == 0 else IDLE_TARGET[tid])
            old = prev["tower_hp"].get(tid)
            pos = TOWER_POS[tid]
            if old is not None and hp < old:
                amt = old - hp
                ev("tower_damage", owner, tid, None, pos, {"amount": amt, "remaining_hp": hp}, self._combat(tid, None, pos, amt))
                if hp <= 0 < old:
                    ev("tower_destroyed", owner, tid, None, pos, {"tower_kind": TOWER_KIND[tid % 3]})
            cur["tower_hp"][tid] = hp
            if r is not None:
                self._target_events(ev, tid, owner, None, prev, visible_target, tid in prev["tgt"])
            cur["tgt"][tid] = visible_target
            towers.append({"entity_id": tid, "owner": owner, "tower_kind": TOWER_KIND[tid % 3], "position": list(pos),
                           "hitpoints": max(0.0, hp), "max_hitpoints": mhp,
                           "tower_troop_id": self._tower_troop_id(owner, tid % 3 == 0), "shield": 0.0, "active": hp > 0,
                           "visible_target": visible_target, "status": [],
                           "effect_states": self._effects(r, tid, owner, prev, cur, ev, tick) if r is not None else [],
                           "attack_state": self._attack(r, visible_target) if r is not None and hp > 0 else None})

        # characters
        entities = []
        for owner, r in unit_rows:
            sid = int(r[E["id"]])
            eid = ENTITY_BASE + sid
            rname = self.name(int(r[E["row"]]))
            if rname is None:                      # an enemy unit underground: a trail naming no row
                self.stats["trail_skipped"] += 1
                continue
            info = self.m["row"].get(rname)
            if info is None or info["type"] != "Character":
                self.stats["unit_unmapped:" + rname] += 1
                continue
            cid = self.m["row_card"].get(rname)
            pos = self.absolute(int(r[E["x"]]), int(r[E["y"]]))
            new = eid not in self.first_seen
            if new:
                self.row_of[eid] = rname
            hp, mhp, shield = int(r[E["hp"]]), int(r[E["max_hp"]]), int(r[E["shield"]])
            if hp < 0:                             # no health bar on the seat's screen: unhurt as far as it can tell
                hp = mhp
                self.stats["hp_filled"] += 1
            if shield < 0:
                shield = int(round(mhp * info.get("shield_per_hp", 0.0)))
            if new:
                self.first_seen[eid] = tick
                self.group_of[eid] = self._group(owner, cid, tick, pos, eid)
                if self.group_of[eid]["kind"] == "spawn_wave" and base_card(cid) not in self.decks[owner]:
                    parent = self._spawner(owner, rname, pos, prev, cur)
                    if parent is not None:          # native files a spawned unit under its spawner's card and group
                        self.card_override[eid], self.group_of[eid] = parent
                ev("spawn", owner, eid, cid, pos)
            cid = self.card_override.get(eid, cid)
            deploying = int(r[E["deploy_ms"]]) > 0
            vel = None if eid not in prev["pos"] else [v / dt for v in self.absolute_delta(int(r[E["dx"]]), int(r[E["dy"]]))]
            old = prev["hp"].get(eid)
            if old is not None and hp < old:
                amt = float(old - hp)
                ev("damage", owner, eid, cid, pos, {"amount": amt, "remaining_hp": float(hp)}, self._combat(eid, cid, pos, amt))
            tgt = target_of(r)
            self._target_events(ev, eid, owner, cid, prev, tgt, eid in prev["pos"])
            self._ability_event(r, eid, owner, cid, tick, dt, ev)
            building = info.get("building") or bool(int(r[E["flags"]]) & F["building"])
            fl = int(r[E["flags"]])
            hidden = bool(fl & (F["hidden"] | F["invisible"]))
            evo = self._evolution_state(rname, cid)
            kind = self._entity_kind(cid)
            # native reports the movement component's speed (the row's speed after buffs), not the distance moved
            # (0 while it stands, attacks or deploys: native reads the speed of the step just taken)
            moving = int(r[E["state"]]) == 1
            speed = int(round(info.get("speed", 0) * int(r[E["speed_percent"]]) / 100)) if moving and not deploying else 0
            entities.append({
                "entity_id": eid, "owner": owner, "card_id": cid, "entity_kind": kind,
                "position": list(pos), "velocity": vel, "hitpoints": float(hp), "max_hitpoints": float(mhp),
                "shield": float(max(0, shield)), "age_ms": (tick - self.first_seen[eid]) * TICK_MS,
                "visible_target": tgt, "source_entity": None, "causal_group": self.group_of[eid],
                "native_data_global_id": info["gid"],
                "effect_states": self._effects(r, eid, owner, prev, cur, ev, tick),
                "attack_state": self._attack(r, tgt),
                "movement_runtime": {"version": "movement-runtime.v1", "phase": "unavailable" if building else "unknown",
                                     "effective_speed": None if building else speed, "effect_scaled_speed": None,
                                     "movement_delta": None, "classic_charge_phase": "unavailable",
                                     "classic_charge_progress": None if building else -1,
                                     "classic_charge_speed_multiplier": 0, "observed_tick": tick, "complete": False},
                "deployment_runtime": {"version": "deployment-runtime.v1", "phase": "deploying" if deploying else "active",
                                       "remaining_native_ms": int(r[E["deploy_ms"]]),
                                       "remaining_wall_ms": int(r[E["deploy_ms"]]),
                                       "configured_deploy_time_ms": int(info.get("deploy_ms") or 1000),
                                       "observed_step_native_ms": TICK_MS, "observed_tick": tick, "complete": True},
                "visibility_state": {"phase": "hidden" if hidden else "visible", "public_by_owner": {},
                                     "targetable_by_owner": {}, "area_damage_eligible": None,
                                     "transition_remaining_ms": None, "version": "visibility-state.v1"},
                "evolution_state": evo,
            })
            cur["pos"][eid], cur["hp"][eid], cur["tgt"][eid] = pos, hp, tgt
            cur["ents"][eid] = (owner, cid, pos)

        # projectiles and area effects
        unit_pos = {e["entity_id"]: (e["owner"], e["card_id"], e["position"]) for e in entities}
        for owner, r in other_rows:
            sid = int(r[E["id"]])
            eid = ENTITY_BASE + sid
            rname = self.name(int(r[E["row"]]))
            info = self.m["row"].get(rname) if rname else None
            if info is None:
                self.stats["other_unmapped:" + str(rname)] += 1
                continue
            pos = self.absolute(int(r[E["x"]]), int(r[E["y"]]))
            new = eid not in self.first_seen
            if new:
                self.first_seen[eid] = tick
            cid = self.m["row_card"].get(rname)
            vel = None if eid not in prev["pos"] else [v / dt for v in self.absolute_delta(int(r[E["dx"]]), int(r[E["dy"]]))]
            if int(r[E["kind"]]) == 3:
                if new:
                    self.proj_source[eid] = self._shooter(owner, rname, cid, pos, unit_pos)
                src, src_card = self.proj_source[eid]
                card = cid if cid is not None else src_card
                ax, ay = int(r[E["aim_x"]]), int(r[E["aim_y"]])
                aim = None if (ax, ay) == (-1, -1) else list(self.absolute(ax, ay))
                if new:
                    self.group_of[eid] = {"kind": "volley", "handle": f"volley:{self.seat}:{eid}", "source_card_id": card,
                                          "parent_entity_id": src, "version": "causal-group-ref.v1"}
                entities.append({
                    "entity_id": eid, "owner": owner, "card_id": card, "entity_kind": "projectile", "position": list(pos),
                    "velocity": vel, "hitpoints": None, "max_hitpoints": None, "shield": None,
                    "age_ms": (tick - self.first_seen[eid]) * TICK_MS, "visible_target": None, "source_entity": None,
                    "causal_group": self.group_of[eid], "native_data_global_id": info["gid"],
                    "projectile_state": {"projectile_id": f"projectile:{eid}", "phase": "in_flight", "source_entity": src,
                                         "source_card_id": None if cid is not None else src_card,
                                         "target_entity": target_of(r), "target_position": aim, "velocity": vel,
                                         "homing": False,
                                         "attributes": {"native_projectile_data_global_id": info["gid"]},
                                         "version": "projectile-state.v1"}})
            else:
                if new:
                    self.group_of[eid] = {"kind": "persistent_effect", "handle": f"area:{self.seat}:{eid}", "source_card_id": cid,
                                          "parent_entity_id": None, "version": "causal-group-ref.v1"}
                entities.append({
                    "entity_id": eid, "owner": owner, "card_id": cid,
                    "entity_kind": self._entity_kind(cid) if cid is not None else "effect", "position": list(pos),
                    "velocity": [0.0, 0.0], "hitpoints": None, "max_hitpoints": None, "shield": None,
                    "age_ms": (tick - self.first_seen[eid]) * TICK_MS, "visible_target": None, "source_entity": None,
                    "causal_group": self.group_of[eid], "native_data_global_id": info["gid"]})
            cur["pos"][eid] = pos
            cur["ents"][eid] = (owner, cid, pos)

        for eid, (owner, cid, pos) in prev["ents"].items():
            if eid not in cur["ents"]:
                ev("death_or_despawn", owner, eid, cid, pos)
                self.first_seen.pop(eid, None)
                self.group_of.pop(eid, None)
                self.proj_source.pop(eid, None)
                self.card_override.pop(eid, None)
                self.row_of.pop(eid, None)

        players, own = self._players(obs, towers, mask)
        self._check_ability_binding(own, entities, players[self.seat]["deck"])
        action_mask = self._action_mask(obs, mask, own, entities)
        result = self.h(obs, "result")
        ended = result != 0
        winner = None
        if ended:
            winner = self.seat if result == 1 else (self.enemy if result == 2 else None)
        elapsed = self.h(obs, "time_ms")
        out = {"tier": "fair", "tick": tick, "owner": self.seat,
               "time": {"elapsed_ms": tick * TICK_MS, "remaining_ms": max(0, 300_000 - tick * TICK_MS),
                        "server_time_ms": tick * TICK_MS,
                        "elixir_multiplier": float(round(self.base_full_bar / max(1, self.h(obs, "full_bar_ms")))),
                        "tick_ms": TICK_MS},
               "phase": "overtime" if self.h(obs, "overtime") else "normal",
               "players": players, "towers": towers, "entities": entities,
               "events": [e for e in events if prev["tick"] < e["tick"] <= tick or self.prev is None],
               "action_mask": action_mask, "pending_actions": [], "episode_id": self.episode_id,
               "terminal": {"ended": ended, "winner": winner, "result_by_owner": [0.0, 0.0], "reason": None,
                            "terminal_tick": tick if ended else None},
               "metadata": {"entity_overflow_count": self.h(obs, "entity_overflow"), "crforge_time_ms": elapsed},
               "version": "observation.v1"}
        self.prev = {"tick": tick, **cur}
        return out

    # ---- plays
    def _own_plays(self, obs, tick, prev, ev):
        """The seat's own commands that ran since the last frame: a pending row gone."""
        rows = []
        for k in range(self.s.pending_rows):
            card, x, y, t = (self.h(obs, n, k) for n in ("pending_card", "pending_x", "pending_y", "pending_ticks"))
            if card >= 0:
                rows.append((card, x, y, t))
        hand = self.hv(obs, "hand_card")
        forms = self.hv(obs, "hand_form")
        for vid, f in zip(hand, forms):
            if vid >= 0:
                self.form_of_card[vid] = f
        refused = self.h(obs, "last_run_refusal") != 0
        for card, x, y, t in self.own_pending:
            if any(r[:3] == (card, x, y) for r in rows):
                continue
            if refused:
                self.stats["own_play_refused_at_run"] += 1
                continue
            cid = self.card_of_vocab(card)
            if cid is None:
                continue
            at = min(tick, prev["tick"] + max(1, t))
            pos = self.absolute(x, y)
            self._record_play(self.seat, cid, self.form_of_card.get(card, 0), pos, at, ev)
        self.own_pending = rows

    def _enemy_plays(self, obs, tick, prev, ev):
        count = self.h(obs, "enemy_play_count")
        for i in range(min(self.s.enemy_play_rows, count)):
            number = count - i
            state = self.enemy_play_rows.setdefault(number, {"emitted": False})
            if state["emitted"]:
                continue
            card = self.h(obs, "enemy_play_card", i)
            if card < 0:
                continue
            cid = self.card_of_vocab(card)
            if cid is None:
                self.stats["enemy_card_unmapped"] += 1
                state["emitted"] = True
                continue
            cast = self.card_of_vocab(self.h(obs, "enemy_play_cast", i))
            form = max(0, self.h(obs, "enemy_play_form", i))
            x, y = self.h(obs, "enemy_play_x", i), self.h(obs, "enemy_play_y", i)
            pos = None if (x, y) == (-1, -1) else self.absolute(x, y)
            at = max(prev["tick"] + 1, tick - self.h(obs, "enemy_play_ticks", i) + 1)
            self._record_play(self.enemy, cid, form, pos, min(at, tick), ev, cast=cast)
            state["emitted"] = True

    def _record_play(self, owner, cid, form, pos, at, ev, cast=None):
        eff = cid
        cost = self.m["cost"].get(cid, 0.0)
        if cid == MIRROR:
            played = self.own_played if owner == self.seat else [c for c in (cast,) if c is not None]
            eff = base_card(played[-1]) if played else None
            if eff is None or eff == MIRROR:
                self.stats["mirror_unresolved"] += 1
                return
            cost = self.m["cost"].get(eff, 0.0) + 1.0
        if owner == self.seat and cid != MIRROR:
            self.own_played.append(cid)
        self.seq += 1
        handle = f"deploy:{owner}:{self.seq}"
        self.recent_plays.append((at, owner, eff, pos, handle))
        self.recent_plays = [p for p in self.recent_plays if at - p[0] <= 120]
        if cid not in self.revealed[owner]:
            self.revealed[owner].append(cid)
        ev("action_executed", owner, None, cid, pos,
           {"visible_card_id": cid, "effective_card_id": eff, "native_effective_card_id": eff, "effective_cost": cost,
            "form_code": int(form), "native_form_code": int(form),
            "played_form": {0: "BasicForm", 1: "EvoForm", 2: "HeroForm"}.get(int(form), "BasicForm"),
            "source": "native_card_play"}, at=at)

    def _group(self, owner, cid, tick, pos, eid):
        base = base_card(cid)
        best = None
        for at, o, card, ppos, handle in reversed(self.recent_plays):
            if o != owner or card != base or tick - at > 40:
                continue
            d = 0 if ppos is None else (ppos[0] - pos[0]) ** 2 + (ppos[1] - pos[1]) ** 2
            if d <= 4500 ** 2 and (best is None or d < best[0]):
                best = (d, handle)
        if best:
            return {"kind": "deployment", "handle": best[1], "source_card_id": base, "parent_entity_id": None,
                    "version": "causal-group-ref.v1"}
        return {"kind": "spawn_wave", "handle": f"spawn:{owner}:{eid}", "source_card_id": cid, "parent_entity_id": None,
                "version": "causal-group-ref.v1"}

    def _spawner(self, owner, rname, pos, prev, cur):
        """A unit no play explains (a Witch's skeleton, a Tombstone's, a Golem's golemites): the nearest
        friendly unit of another row, seen last frame or already listed in this one (a Witch's first skeletons
        come with her), within 3.5 tiles, as the screen shows it spawning."""
        best = None
        for eid, (o, card, p) in list(prev["ents"].items()) + list(cur["ents"].items()):
            if o != owner or card is None or eid not in self.row_of or self.row_of[eid] == rname:
                continue
            d = (p[0] - pos[0]) ** 2 + (p[1] - pos[1]) ** 2
            if d <= 3500 ** 2 and (best is None or d < best[0]):
                best = (d, card, self.group_of[eid])
        if best is None:
            return None
        self.stats["spawn_attributed"] += 1
        return best[1], best[2]

    def _shooter(self, owner, rname, cid, pos, unit_pos):
        """A projectile's source as the screen shows it: a spell's leaves the king tower; another's, the nearest
        friendly unit whose row fires it, else the nearest friendly tower."""
        if cid is not None and self.m["kind"].get(cid) == "spell":
            return 3 * owner, None
        best = None
        for eid, (o, card, p) in unit_pos.items():
            if o != owner:
                continue
            d =(p[0] - pos[0]) ** 2 + (p[1] - pos[1]) ** 2
            if best is None or d < best[0]:
                best = (d, eid, card)
        towers = [(TOWER_POS[t][0] - pos[0]) ** 2 + (TOWER_POS[t][1] - pos[1]) ** 2 for t in (3 * owner, 3 * owner + 1, 3 * owner + 2)]
        tbest = min(range(3), key=lambda k: towers[k])
        if "Tower" in rname or "King" in rname or best is None or towers[tbest] < best[0]:
            self.stats["projectile_source_tower"] += 1
            return 3 * owner + tbest, None
        self.stats["projectile_source_unit"] += 1
        return best[1], best[2]

    # ---- per entity
    def _entity_kind(self, cid):
        if cid is None:
            return "effect"
        if cid // 1_000_000 in (13, 203):
            return "unknown"
        return {"troop": "troop", "building": "building", "spell": "spell", "hero": "hero"}.get(self.m["kind"].get(cid), "unknown")

    def _evolution_state(self, rname, cid):
        """An evolved unit (a row of an evolved card, 13xxxxxx): EVOLVED, active, as native's spawn link."""
        if cid is None or cid // 1_000_000 != 13:
            return None
        base = base_card(cid)
        e = self.m["evolution"].get(str(base))
        if e is None:
            return None
        req, base_form, evo_form = e
        return {"card_id": base, "deck_slot": None, "phase": "evolved", "base_form_id": base_form, "current_form_id": evo_form,
                "next_form_id": None, "cycle_required": None, "cycle_remaining": None, "ready": None, "active": True,
                "deployments_in_cycle": None, "attributes": {}, "version": "evolution-runtime-state.v1"}

    def _attack(self, r, tgt):
        """phase_runtime.resolve_attack_runtime's rule on crforge's TargetingState timers."""
        E = self.E
        load, timer = int(r[E["load_ms"]]), int(r[E["attack_ms"]])
        if load > 0:
            return {"phase": "cooldown", "target_entity": tgt, "cooldown_remaining_ms": load, "interrupted": False,
                    "version": "attack-state.v1"}
        if tgt is None and timer == 0:
            return {"phase": "idle", "target_entity": None, "version": "attack-state.v1"}
        return {"phase": "unknown", "target_entity": tgt, "version": "attack-state.v1"}

    def _effects(self, r, eid, owner, prev, cur, ev, tick):
        E = self.E
        out, now = [], {}
        for k in range(min(int(r[E["buff_count"]]), self.s.buff_slots)):
            b = int(r[E[f"buff_{k}"]])
            if b < 0:
                continue
            name = self.buff_names[b] if b < len(self.buff_names) else None
            gid = self.m["buff"].get(name)
            if gid is None:
                self.stats["buff_unmapped:" + str(name)] += 1
                continue
            ms = int(r[E[f"buff_ms_{k}"]])
            now[gid] = None if ms < 0 else ms
            out.append({"effect_id": f"buff:{gid}", "kind": "unknown", "source_entity": None, "source_owner": None,
                        "remaining_ms": now[gid], "active": True,
                        "attributes": {"native_buff_global_id": gid, "native_buff_name": name}, "version": "effect-state.v1"})
        before = prev["buffs"].get(eid, {})
        for gid in now.keys() - before.keys():
            ev("effect_apply", owner, eid, None, None, {"buff_global_id": gid, "count_delta": 1, "remaining_ms": now[gid]})
        for gid in before.keys() - now.keys():
            ev("effect_remove", owner, eid, None, None, {"buff_global_id": gid, "count_delta": 1})
        cur["buffs"][eid] = now
        return out

    def _target_events(self, ev, eid, owner, cid, prev, tgt, seen_before):
        old = prev["tgt"].get(eid)
        if seen_before:
            if old == tgt:
                return
            if tgt is None:
                ev("target_lose", owner, eid, cid)
            elif old is None:
                ev("target_acquire", owner, eid, cid, None, {"target_entity": tgt})
            else:
                ev("target_change", owner, eid, cid, None, {"target_entity": tgt})
        elif tgt is not None:
            ev("target_acquire", owner, eid, cid, None, {"target_entity": tgt})

    def _ability_event(self, r, eid, owner, cid, tick, dt, ev):
        """A champion's ability ran within the window: both players see the cast (crforge's ability_ticks)."""
        t = int(r[self.E["ability_ticks"]])
        if 0 <= t < dt:
            base = base_card(cid)
            self.stats["ability_activation_seen:" + ("own" if owner == self.seat else "enemy")] += 1
            ev("ability_activation", owner, eid, base, None,
               {"source_card_id": base, "fair_ability_activation_exact": True}, at=tick - t)

    @staticmethod
    def _combat(target, cid, pos, amount):
        return {"kind": "damage", "source_entity": None, "source_card_id": None, "target_entity": target,
                "target_card_id": cid, "position": list(pos), "amount": float(amount), "effect_id": None,
                "projectile_id": None, "ability_id": None, "evolution_form_id": None, "visible_by_owner": {},
                "attributes": {}, "version": "combat-event.v1"}

    # ---- players and the mask
    def _players(self, obs, towers, mask):
        lost = {0: 0, 1: 0}
        for t in towers:
            if t["hitpoints"] <= 0:
                lost[t["owner"]] += 3 if t["tower_kind"] == "king" else 1
        own_deck = [self.card_of_vocab(v) for v in self.hv(obs, "deck")]
        hand_v = self.hv(obs, "hand_card")
        hand_cards = [self.card_of_vocab(v) if v >= 0 else None for v in hand_v]
        forms = self.hv(obs, "hand_form")
        costs = self.hv(obs, "hand_cost")
        queue = [self.card_of_vocab(v) for v in self.hv(obs, "queue") if v >= 0]
        hand = [c for c in hand_cards if c is not None]
        cycle = queue + [c for c in own_deck if c not in hand and c not in queue]
        elixir = self.h(obs, "elixir") / 10000.0
        runtime = {}
        for k, c in enumerate(hand_cards):
            if c is None:
                continue
            eff, cost = c, float(max(0, costs[k]))
            if c == MIRROR and self.own_played:
                eff = base_card(self.own_played[-1])
                cost = self.m["cost"].get(eff, 0.0) + 1.0
            runtime[str(k)] = {"hand_slot": k, "visible_card_id": c, "effective_card_id": eff, "native_effective_card_id": eff,
                               "effective_cost": cost, "form_code": int(max(0, forms[k])), "native_form_code": int(max(0, forms[k]))}
        evo_counts = self.hv(obs, "deck_evolution")
        evolution = []
        for slot, cid in enumerate(own_deck):
            e = self.m["evolution"].get(str(cid))
            if not e:
                continue
            req, base_form, evo_form = e
            done = max(0, evo_counts[slot]) if self.slots[self.seat][slot] & 1 else 0
            ready = done >= req
            evolution.append({"card_id": cid, "deck_slot": slot,
                              "phase": "ready" if ready else ("base" if done == 0 else "cycling"),
                              "base_form_id": base_form, "current_form_id": None, "next_form_id": evo_form,
                              "cycle_required": req, "cycle_remaining": max(0, req - done), "ready": ready, "active": None,
                              "deployments_in_cycle": done, "attributes": {}, "version": "evolution-runtime-state.v1"})
        abilities = []
        for k in range(self.s.ability_slots):
            champ = self.h(obs, "ability_champion", k)
            if champ < 0:
                continue
            base = self._ability_card(self.name(champ), own_deck)
            spec = self.m["ability"].get(str(base))
            if spec is None:
                self.stats["ability_unmapped:" + str(self.name(champ))] += 1
                continue
            unit = self.h(obs, "ability_unit", k)
            charges = self.h(obs, "ability_charges", k)
            abilities.append({"ability_id": spec["ability_id"], "source_entity": ENTITY_BASE + unit if unit >= 0 else None,
                              "phase": BUTTON_PHASE.get(self.h(obs, "ability_state", k), "unknown"),
                              "elixir_cost": float(spec["cost"]) if spec["cost"] is not None else None,
                              "cooldown_ms": int(spec["cooldown_ms"] or 0),
                              "remaining_cooldown_ms": max(0, self.h(obs, "ability_cooldown_ms", k)),
                              "charges": None if charges < 0 else charges,
                              "available": bool(mask[self.s.first_ability + k]),
                              "attributes": {"controller_slot": k + 1, "source_card_id": base, "crforge_slot": k},
                              "version": "ability-runtime-state.v1"})
        players = []
        for owner in (0, 1):
            row = {"owner": owner, "crowns": min(3, lost[1 - owner]), "tower_ids": [3 * owner, 3 * owner + 1, 3 * owner + 2],
                   "revealed_cards": list(self.revealed[owner])}
            if owner == self.seat:
                row.update({"elixir_exact": elixir, "elixir_visible": elixir, "hand": hand,
                            "next_card": self.card_of_vocab(self.h(obs, "next_card")) if self.h(obs, "next_card") >= 0 else None,
                            "deck": own_deck, "cycle": cycle, "private_state_visible": True,
                            "evolution_runtime_states": evolution, "ability_runtime_states": abilities,
                            "metadata": {"hand_slot_count": 4,
                                         "hand_slot_by_card": {str(c): k for k, c in enumerate(hand_cards) if c is not None},
                                         "hand_runtime_by_slot": runtime, "native_hand_capacity": 4}})
            else:
                row.update({"elixir_exact": None, "elixir_visible": None, "hand": [], "next_card": None, "deck": [], "cycle": [],
                            "private_state_visible": False, "metadata": {}})
            players.append(row)
        return players, {"hand": hand_cards, "runtime": runtime, "elixir": elixir, "abilities": abilities}

    def _check_ability_binding(self, own, entities, deck):
        """FirstLight binds an ability source to exactly one deck card (native_actions.ability_source_card_id):
        the state's source card, the unit's card (hero forms to their base), its evolution card. When the unit
        crforge names does not bind that way (a hero form's row the tables file under another card), the
        ability is shown as unavailable with no source rather than as an input the tensorizer refuses."""
        deck = {int(c) for c in deck if c is not None}
        by_id = {e["entity_id"]: e for e in entities}
        for a in own["abilities"]:
            src = a["source_entity"]
            if src is None:
                continue
            e = by_id.get(src)
            cands = {a["attributes"].get("source_card_id")}
            if e is not None:
                if e.get("card_id") is not None:
                    cands.add(int(HERO_FORM_TO_BASE_CARD.get(int(e["card_id"]), e["card_id"])))
                if e.get("evolution_state"):
                    cands.add(int(e["evolution_state"]["card_id"]))
            if e is None or len({c for c in cands if c is not None} & deck) != 1:
                if e is not None and a["attributes"].get("source_card_id") in deck:
                    # the unit is the champion the slot follows: file it under the ability's card
                    e["card_id"] = a["attributes"]["source_card_id"]
                    e["evolution_state"] = None
                    self.stats["ability_source_rebound"] += 1
                    continue
                a["source_entity"] = None
                a["available"] = False
                self.stats["ability_unbound"] += 1

    def _ability_card(self, rname, own_deck):
        """The own deck card whose ability a champion slot follows: the row's card when it has an ability,
        else the deck's ability card whose name starts the row's name (e.g. Knight -> KnightHero), else the
        deck's only ability card. Static, public facts of the seat's own deck."""
        with_ability = [c for c in own_deck if str(c) in self.m["ability"]]
        base = base_card(self.m["row_card"].get(rname))
        if base in with_ability:
            return base
        names = {c: n for n, c in self.m["deck_card"].items()}
        by_name = [c for c in with_ability if rname and rname.startswith(names.get(c, "?"))]
        if len(by_name) == 1:
            return by_name[0]
        return with_ability[0] if len(with_ability) == 1 else None

    def _action_mask(self, obs, mask, own, entities):
        s = self.s
        per = s.cols * s.rows
        hand_ok, masks, slots = [], {}, {}
        reserved = self.h(obs, "elixir_reserved") / 10000.0
        for k in range(s.hand_slots):
            cid = own["hand"][k]
            bits = mask[1 + k * per: 1 + (k + 1) * per]
            ok = cid is not None and bool(bits.any())
            if ok and own["runtime"][str(k)]["effective_card_id"] == MIRROR:
                # Mirror with nothing to repeat yet: FirstLight's contract has no card for it (native shows it closed)
                ok = False
                self.stats["mirror_closed_unresolved"] += 1
            hand_ok.append(ok)
            slots[str(k)] = "legal" if ok else "unavailable"
            if not ok:
                continue
            rt = own["runtime"][str(k)]
            fp = self.m["footprint"].get(str(rt["effective_card_id"]))
            even = fp is not None and int(fp[0]) % 2 == 0
            grid = [[False] * 18 for _ in range(32)]
            for idx in bits.nonzero()[0]:
                row, col = divmod(int(idx), s.cols)
                gx, gy = self.cell_of_tile(col, row, even)
                if 0 <= gx < 18 and 0 <= gy < 32:
                    grid[gy][gx] = True
            # Native files a slot's placement mask under the card it plays (Mirror: the repeated card), not the visible one.
            entry = {"card_id": rt["effective_card_id"], "shape": [32, 18], "row_major": grid, "effective_cost": rt["effective_cost"],
                     "form_code": rt["form_code"], "native_form_code": rt["form_code"], "visible_card_id": cid,
                     "effective_card_id": rt["effective_card_id"], "native_effective_card_id": rt["effective_card_id"],
                     "form": {0: "base", 1: "evolved", 2: "hero"}.get(rt["form_code"], "base"), "reasons": []}
            if fp is not None:
                entry["footprint_width_tiles"], entry["footprint_height_tiles"] = fp
                entry["model_subcell_offset"] = [0.5 if int(fp[0]) % 2 == 0 else 0.0, 0.5 if int(fp[1]) % 2 == 0 else 0.0]
            masks[str(k)] = entry
        sources = [a["source_entity"] for a in own["abilities"] if a["available"] and a["source_entity"] is not None
                   and any(e["entity_id"] == a["source_entity"] for e in entities)]
        return {"kinds": {"wait": True, "wait_until_affordable": not any(hand_ok), "play_card": any(hand_ok),
                          "activate_ability": bool(sources)},
                "hand_slots": hand_ok, "placement_masks": masks, "ability_sources": sorted(sources), "target_entities": [],
                "reasons": {"decision_ready": True, "slots": slots, "raw_elixir": own["elixir"], "reserved_elixir": reserved,
                            "effective_elixir": max(0.0, own["elixir"] - reserved),
                            "pending_action_count": len(self.own_pending)}}

    # ---- tiles <-> V4 cells
    def cell_of_tile(self, col, row, even):
        """The V4 cell (absolute grid) whose play lands where crforge's tile (seat frame) does."""
        ax, ay = self.abs_tile(col, row)
        if not even:
            return ax, ay
        # V4 places an even building at the corner (gx + 1, gy + 1) tiles (cell + model_subcell_offset 0.5)
        cx, cy = self.even_corner(col, row)
        return cx - 1, cy - 1

    def even_corner(self, col, row):
        """The absolute corner (in tiles) an even building dropped at the seat tile's centre lands on."""
        if EVEN_CORNER_FRAME == "absolute":
            return self.abs_tile(col, row)
        # the seat frame's lowest corner, in absolute tiles
        return (18 - col, row) if self.seat == 0 else (col, 32 - row)

    def action_of(self, slot, gx, gy, even):
        """A V4 play (hand slot, absolute cell) -> the crforge action, or None when no tile lands there."""
        s = self.s
        if even:
            for col in range(s.cols):
                for row in range(s.rows):
                    if self.cell_of_tile(col, row, True) == (gx, gy):
                        return s.play(slot, col, row)
            return None
        col, row = self.seat_tile(gx, gy)
        return s.play(slot, col, row)
