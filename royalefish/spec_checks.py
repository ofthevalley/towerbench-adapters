"""Checks for the 12m specialist (spec-rf-mgiant-v3634) that the smoke games do not cover.

  audit        hidden-information audit (run_games.Runner.audit, unchanged): every decision's model input is rebuilt
               from a field block with every hidden field (bar the four ruled public) and the other seat's seat
               fields scrambled, and Ready/NotEnoughElixir swapped; it must be bit-identical. The specialist on its
               deck (pool 9) against ScriptedBot on pool decks, both seats.
  determinism  the same seeded game twice: the same actions.
  land         the encoder constant in use: clock offset and the age of an enemy play at first sight, from a game.

Usage: python spec_checks.py MODE --install ... --tables ... --pool .../decks.json --out out.json [--games N]
Env: RF_HOME, RF_TABLE (as for rf_crforge).
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rf_crforge as RC  # noqa: E402
import rf_spec as RS  # noqa: E402
import run_games as RG  # noqa: E402
from crforge_env import LadderConfig, ScriptedBot, VectorBattle  # noqa: E402
from crforge_env.fields import Registry  # noqa: E402

ENTRY = "spec-rf-mgiant-v3634"
CKPT = RC.RF / "models/H-minion-giant-28-lightning-v3634.pt"
SHA = "3051f84c9159094472ede45688b642f1222be2c8c6855e1694d2475ec72e30e7"
LAND = 30
FORM = {"normal": 0, "evo": 1, "hero": 2}


def pool_deck(pool, i):
    c = pool[i - 1]["crforge"]
    return {"d": c["cards"], "f": [FORM[f] for f in c["forms"]], "tower": c["tower"]}


class SpecRunner(RG.Runner):
    def __init__(self, a):   # RG.Runner.__init__ without loading B-general-12m-424k
        self.a = a
        self.v = VectorBattle(1, 1, install=a.install, tables=a.tables, fields=True,
                              config=LadderConfig(decision_ticks=5, level=11, tower_level=11, mask_version=2),
                              jvm_args=["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-XX:CICompilerCount=2", "-Xmx1g"])
        self.v.set_autoreset(False)
        self.reg = Registry.from_metadata(self.v.metadata["fields"])
        self.static = RC.Static(self.v.vocabulary, self.v.buff_names, a.tables)
        self.model = RS.load_model_12m(CKPT, SHA)
        self.s = self.v.schema
        self.all = self.reg.views(self.v.fields)
        self.Adapter = RS.adapter_12m_class()

    def game(self, deck0, deck1, spec_seat, seed, audit=False, probe=False):
        v, s = self.v, self.s
        from crforge_env import SideSetup
        bits = {0: 0, 1: int(s.slot_evolution), 2: int(s.slot_hero)}
        v.reset([seed], [deck0["d"]], [deck1["d"]], [[bits[f] for f in deck0["f"]]], [[bits[f] for f in deck1["f"]]],
                [SideSetup(towers=deck0["tower"])], [SideSetup(towers=deck1["tower"])])
        bot = self.Adapter(self.static, self.model, seed=seed * 2 + spec_seat, land=LAND)
        bot.view_ticks = 5
        sb = ScriptedBot().bind(v)
        view = self.reg.view(v.fields, RC.READS + RC.ENEMY_ABILITY_READS)
        rng = np.random.default_rng([seed, 1 - spec_seat])
        st = {"audit": {"checked": 0, "diff": 0, "examples": []}}
        actions, ms, first_sight = [], [], []
        while not v.dones[0]:
            tick = int(self.all["game.tick"][0])
            acts = np.zeros((1, 2), np.int32)
            t0 = time.perf_counter()
            n_hist = sum(1 for h in bot.mem.history if not h[1])
            a = bot.act(view, spec_seat, v.masks[0, spec_seat], 0, s.first_ability)
            ms.append((time.perf_counter() - t0) * 1000)
            if probe and tick % RC.DECISION_TICKS == 0 and bot.last_input is not None and len(first_sight) < 5:
                # an enemy play that entered the history at this view: its M row age (model units, /600 ticks)
                if sum(1 for h in bot.mem.history if not h[1]) > n_hist:
                    M = bot.last_input["M"][0]
                    rows = M[M[:, 2] == 0]
                    if len(rows):
                        first_sight.append({"tick": tick, "age_ticks": round(float(rows[-1][5]) * 600, 1),
                                            "clock_input": int(self.last_clock(bot, view, spec_seat)) - tick})
            if audit and tick % RC.DECISION_TICKS == 0 and bot.last_input is not None:
                self.audit(bot, view, spec_seat, st)
            acts[0, spec_seat] = a
            acts[0, 1 - spec_seat] = int(sb(v.observations[0, 1 - spec_seat], v.masks[0, 1 - spec_seat], rng))
            if a:
                actions.append((tick, int(a)))
            v.step(acts)
        info = v.info(0)
        return {"seed": seed, "spec_seat": spec_seat, "winner": info["winner"], "tick": info["tick"],
                "illegal_spec": info[f"illegal_{spec_seat}"], "actions": actions, "audit": st["audit"],
                "ms_mean": round(float(np.mean(ms)), 2), "stats": {k: v for k, v in bot.stats.items() if not isinstance(v, dict)},
                "unknown_cards": bot.stats["unknown_cards"], "unmapped_rows": bot.stats["unmapped_rows"],
                "first_sight": first_sight}

    def last_clock(self, bot, view, seat):
        old = RC.LAND
        RC.LAND = bot.land
        try:
            return bot.state(view, seat, 0)[0]["tick"]
        finally:
            RC.LAND = old


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("audit", "determinism", "land"))
    for k in ("--install", "--tables", "--pool", "--out"):
        ap.add_argument(k, required=True)
    ap.add_argument("--games", type=int, default=2)
    a = ap.parse_args()
    pool = json.load(open(a.pool))["decks"]
    r = SpecRunner(a)
    own = pool_deck(pool, RS.spec_decks()[ENTRY]["pool_id"])
    rng = np.random.default_rng(777)
    out = {"mode": a.mode, "land": LAND, "games": []}
    for g in range(a.games):
        opp = pool_deck(pool, int(rng.integers(1, len(pool) + 1)))
        seat = g % 2
        d0, d1 = (own, opp) if seat == 0 else (opp, own)
        if a.mode == "audit":
            x = r.game(d0, d1, seat, 9100 + g, audit=True)
            x.pop("actions")
        elif a.mode == "land":
            x = r.game(d0, d1, seat, 9200 + g, probe=True)
            x.pop("actions")
        else:
            p = r.game(d0, d1, seat, 9300 + g)
            q = r.game(d0, d1, seat, 9300 + g)
            x = {"seed": 9300 + g, "same_actions": p["actions"] == q["actions"], "n_actions": len(p["actions"]),
                 "winner": [p["winner"], q["winner"]]}
        out["games"].append(x)
        print(json.dumps(x, default=str), flush=True)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    r.v.close()


if __name__ == "__main__":
    main()
