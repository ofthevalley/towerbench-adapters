"""Spec 8.4 checks for the cr-rl adapter.

  roundtrip   pure: every view cell -> crforge seat tile -> the cell a seat-frame point of that tile maps back to,
              both seats (no engine, no model)
  audit       a TowerBench bot (factory ``checks:make_audit``) that runs, beside each seat's adapter, a twin fed the
              same view with every header field and entity column the adapter does not read replaced by random
              values; the model inputs and actions must be identical. Results in the game records' bot_stats.

Usage: python tests/checks.py roundtrip --out out/roundtrip.json
       (audit: run_games.py with CRRL_BOT=audit)
"""
from __future__ import annotations

import copy
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))

READ_HEADER = {"tick", "result", "seat", "elixir", "elixir_reserved", "hand_card", "next_card", "deck", "deck_slot",
               "pending_card", "pending_x", "pending_y", "pending_ticks", "ability_unit", "ability_state",
               "ability_command_ticks", "last_refusal", "enemy_play_count", "enemy_play_card", "enemy_play_form",
               "enemy_play_ticks", "enemy_play_flags", "entity_count"}
READ_ENTITY = {"id", "kind", "side", "row", "x", "y", "hp", "max_hp", "flags", "dx", "dy", "deploy_ms",
               "buff_0", "buff_1", "buff_2", "ability_ticks"}


def roundtrip(out):
    import crrl_crforge as CR

    class Dummy(CR.SeatAdapter):
        def __init__(self, p):
            self.p, self.mirror0 = p, True
    bad = 0
    for p in (0, 1):
        ad = Dummy(p)
        for cell in range(576):
            t = ad.seat_tile_of_cell(cell)
            r, c = divmod(t, 18)
            back = ad.view_cell(c * 1000 + 500, r * 1000 + 500)
            bad += back != cell
            # the battle point the author's env would play (GameEnv._cell_world) against the seat tile's point
            cy, cx = divmod(cell, 18)
            wy = (31 - cy) if p == 1 else cy
            wx, wyy = cx * 1000 + 500, wy * 1000 + 500
            sx, sy = (18000 - wx, wyy) if p == 0 else (wx, 32000 - wyy)
            bad += (sx, sy) != (c * 1000 + 500, r * 1000 + 500)
    res = {"cells": 1152, "mismatches": int(bad)}
    Path(out).write_text(json.dumps(res))
    print(res)


def make_audit(**kw):
    import crrl_bot

    class Audit(crrl_bot.CrRl):
        def new_player(self, env, seat, game):
            import crrl_crforge as CR
            ad = super().new_player(env, seat, game)
            ad.keep_inputs = True
            ad.twin = CR.SeatAdapter(self.static, keep_inputs=True)
            ad.audit = {"calls": 0, "input_diff": 0, "action_diff": 0}
            ad.scr = np.random.default_rng([env, seat, 7])
            return ad

        def player_act(self, player, env, seat):
            import crrl_crforge as CR
            import torch
            h, ents = CR.split_obs(self.vector.observations[env, seat], self.layout)
            m = self.vector.masks[env, seat]
            L = self.layout
            h2 = np.array(h, copy=True)
            for f, idx in L.h.items():
                if f not in READ_HEADER:
                    h2[list(idx)] = player.scr.integers(-5, 30000, len(idx))
            e2 = np.array(ents, copy=True)
            for f, i in L.e.items():
                if f not in READ_ENTITY and len(e2):
                    e2[:, i] = player.scr.integers(-5, 30000, len(e2))
            r1 = copy.deepcopy(player.rng)
            st = player.state
            tw = player.twin
            tw.state = st
            tw.p = player.p
            a2 = tw.act(h2, e2, m, r1)
            torch_state_after_twin = tw.state
            a1 = player.act(h, ents, m, player.rng)
            o1, o2 = player.last_obs, tw.last_obs
            player.audit["calls"] += 1
            if any(not np.array_equal(np.asarray(o1[k]), np.asarray(o2[k])) for k in o1):
                player.audit["input_diff"] += 1
            if a1 != a2:
                player.audit["action_diff"] += 1
            del torch_state_after_twin
            return a1

        def game_stats(self, env, seat):
            out = super().game_stats(env, seat) or {}
            p = self.players.get((env, seat))
            if p is not None:
                out.update({f"audit_{k}": v for k, v in p.audit.items()})
            return out

    return Audit(**kw)


if __name__ == "__main__":
    if sys.argv[1] == "roundtrip":
        roundtrip(sys.argv[sys.argv.index("--out") + 1])
