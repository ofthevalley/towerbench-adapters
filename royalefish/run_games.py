"""Plays ladder games with the RoyaleFish adapter on crforge and reports what the engine refused.

Ladder settings (TowerBench season 1 on crforge): decisions every 5 ticks, level 11 cards and towers, crforge's fixed
20-tick play delay, mask rule 2 (landing tiles). The adapter answers on every request and decides on RoyaleFish's
10-tick rhythm. Each adapter is handed a FieldView of its declared reads only, so it cannot read anything else.

Modes:
  smoke   RoyaleFish against crforge's ScriptedBot (home and away) and against itself, on season decks
  audit   hidden-information audit: every decision's model input is rebuilt from a copy of the field block whose
          hidden fields (bar the four ruled public) are scrambled, and from one where the enemy's elixir alone is
          changed; both must be bit-identical to the real input
  determinism  the same games twice with the same seeds: the same actions
Usage: python run_games.py MODE --install ... --tables ... --out out.json [--games N]
"""
from __future__ import annotations

import argparse
import collections
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import rf_crforge as RC  # noqa: E402
from crforge_env import LadderConfig, ScriptedBot, VectorBattle  # noqa: E402
from crforge_env.fields import Registry  # noqa: E402

REFUSALS = {0: "NONE", 1: "MATCH_OVER", 2: "KING_DEAD", 3: "NOT_IN_HAND", 4: "START_COOLDOWN", 5: "CARD_PENDING",
            6: "NOT_ENOUGH_ELIXIR", 7: "NO_TILE", 8: "NO_CHAMPION", 9: "COOLDOWN", 10: "NO_CHARGES", 11: "NOT_CHAMPION",
            12: "ABILITY_PENDING", 13: "CLONE", 14: "FROZEN", 15: "ABILITY_DISABLED", 100: "MASKED", 101: "NOT_MODELLED"}


def slots_of(f):
    return [1 if x == 1 else 2 if x == 2 else 0 for x in f]


def pick_decks(pool, n):
    """A spread of season decks: champions, heroes, evolutions, tunnelling and invisible cards, spells, buildings."""
    want = [lambda d: any(c in d["d"] for c in ("ArcherQueen", "GoldenKnight", "SkeletonKing", "MightyMiner", "Monk", "LittlePrince", "Goblinstein", "BossBandit")),
            lambda d: 2 in d["f"] and 1 in d["f"],
            lambda d: "Miner" in d["d"] or "GoblinDrill" in d["d"],
            lambda d: "Ghost" in d["d"] or "SuspiciousBush" in d["d"],
            lambda d: "Mirror" in d["d"] or "Clone" in d["d"],
            lambda d: "Xbow" in d["d"] or "Mortar" in d["d"],
            lambda d: "Graveyard" in d["d"] or "GoblinBarrel" in d["d"],
            lambda d: "Golem" in d["d"] or "LavaHound" in d["d"]]
    out = []
    for w in want:
        for d in pool:
            if w(d) and d not in out:
                out.append(d); break
    return out[:n]


class Runner:
    def __init__(self, a):
        self.a = a
        self.v = VectorBattle(1, 1, install=a.install, tables=a.tables, fields=True,
                              config=LadderConfig(decision_ticks=5, level=11, tower_level=11, mask_version=2, arena="Arena1"),
                              jvm_args=["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-XX:CICompilerCount=2", "-Xmx1g"])
        self.v.set_autoreset(False)
        self.reg = Registry.from_metadata(self.v.metadata["fields"])
        self.static = RC.Static(self.v.vocabulary, self.v.buff_names, a.tables)
        self.model = RC.load_model()
        self.s = self.v.schema
        self.all = self.reg.views(self.v.fields)    # the runner's own view (refusal codes, checks); never handed to a bot

    def play(self, deck0, deck1, agents, seed, audit=False, cell_mask="crforge"):
        v, s = self.v, self.s
        v.reset([seed], [deck0["d"]], [deck1["d"]], slots0=[slots_of(deck0["f"])], slots1=[slots_of(deck1["f"])])
        bots = []
        for seat, kind in enumerate(agents):
            if kind == "rf":
                ad = RC.RoyaleFishAdapter(self.static, self.model, seed=seed * 2 + seat, cell_mask=cell_mask)
                ad.view_ticks = 5
                bots.append(ad)
            else:
                bots.append(ScriptedBot().bind(v))
        reads = RC.READS + RC.ENEMY_ABILITY_READS
        view = self.reg.view(v.fields, reads)
        rng = [np.random.default_rng([seed, 0]), np.random.default_rng([seed, 1])]
        st = {"refusals": [collections.Counter(), collections.Counter()], "run_refusals": [collections.Counter(), collections.Counter()],
              "ability_run_refusals": [collections.Counter(), collections.Counter()], "errors": [0, 0], "error_msgs": [],
              "actions": [[], []], "aim_mismatch": [0, 0], "aim_checked": [0, 0], "decide_ms": [[], []], "audit": {"checked": 0, "diff": 0, "examples": []}}
        sent = [None, None]
        while not v.dones[0]:
            tick = int(self.all["game.tick"][0])
            acts = np.zeros((1, 2), np.int32)
            for seat in (0, 1):
                # the runner's checks of the last decision's outcome
                lr = int(self.all["own.last_refusal"][0, seat]); rr = int(self.all["own.last_run_refusal"][0, seat])
                ar = int(self.all["own.last_ability_run_refusal"][0, seat])
                if sent[seat] is not None:
                    st["refusals"][seat][REFUSALS.get(lr, lr)] += 1
                    a0, t0 = sent[seat]
                    if 1 <= a0 < s.first_ability and lr == 0:      # a play given: its waiting command carries the tile centre?
                        cell = (a0 - 1) % 576
                        x, y = cell % 18 * 1000 + 500, cell // 18 * 1000 + 500
                        n = int(self.all["own.pending.count"][0, seat])
                        xs = self.all["own.pending.x"][0, seat][:n].tolist(); ys = self.all["own.pending.y"][0, seat][:n].tolist()
                        st["aim_checked"][seat] += 1
                        if not any(abs(x - a) <= 2 and abs(y - b) <= 2 for a, b in zip(xs, ys)):
                            st["aim_mismatch"][seat] += 1
                    sent[seat] = None
                if rr:
                    st["run_refusals"][seat][rr] += 1
                if ar:
                    st["ability_run_refusals"][seat][ar] += 1
                bot = bots[seat]
                try:
                    t0 = time.perf_counter()
                    if isinstance(bot, RC.RoyaleFishAdapter):
                        act = bot.act(view, seat, v.masks[0, seat], 0, s.first_ability)
                        if audit and tick % RC.DECISION_TICKS == 0 and bot.last_input is not None:
                            self.audit(bot, view, seat, st)
                    else:
                        act = int(bot(v.observations[0, seat], v.masks[0, seat], rng[seat]))
                    st["decide_ms"][seat].append((time.perf_counter() - t0) * 1000)
                except Exception as error:  # an adapter error is a wait, counted
                    import traceback
                    st["errors"][seat] += 1
                    if len(st["error_msgs"]) < 5:
                        st["error_msgs"].append(traceback.format_exc()[-1500:])
                    act = 0
                acts[0, seat] = act
                if act:
                    sent[seat] = (act, tick)
                    st["actions"][seat].append((tick, int(act)))
            v.step(acts)
        info = v.info(0)
        f = v.fault(0)
        res = {"seed": seed, "agents": agents, "decks": [deck0["d"], deck1["d"]], "forms": [deck0["f"], deck1["f"]],
               "tick": info["tick"], "winner": info["winner"], "crowns": [info["crowns_0"], info["crowns_1"]],
               "illegal": [info["illegal_0"], info["illegal_1"]], "not_modelled": info["not_modelled"], "truncated": info["truncated"],
               "fault": None if f is None else {"kind": f.kind, "signature": f.signature, "message": str(getattr(f, "message", ""))[:300]},
               "refusals": [dict(c) for c in st["refusals"]], "run_refusals": [dict(c) for c in st["run_refusals"]],
               "ability_run_refusals": [dict(c) for c in st["ability_run_refusals"]],
               "errors": st["errors"], "error_msgs": st["error_msgs"], "aim_checked": st["aim_checked"], "aim_mismatch": st["aim_mismatch"],
               "plays": [sum(1 for _, a in x if a < s.first_ability) for x in st["actions"]],
               "abilities": [sum(1 for _, a in x if a >= s.first_ability) for x in st["actions"]],
               "decide_ms_mean": [round(float(np.mean(x)), 2) if x else None for x in st["decide_ms"]],
               "decide_ms_max": [round(float(np.max(x)), 1) if x else None for x in st["decide_ms"]],
               "adapter_stats": [b.stats if isinstance(b, RC.RoyaleFishAdapter) else None for b in bots],
               "actions": st["actions"]}
        if audit:
            res["audit"] = st["audit"]
        return res

    # ---------------------------------------------------------------- hidden-information audit
    def audit(self, bot, view, seat, st):
        """Rebuild the decision's input from scrambled copies of the block; it must be bit-identical."""
        real = bot.last_input
        block = np.array(self.v.fields, copy=True)
        rng = np.random.default_rng(st["audit"]["checked"])
        for name, f in self.reg.fields.items():
            if f.size == 0:
                continue
            if f.tag == "hidden" and name not in RC.ENEMY_ABILITY_READS:
                block[0, f.offset:f.offset + f.size] = rng.integers(-5, 3000, f.size)
        # the other seat's view is hidden from this one (the enemy's elixir, hand, queue, pending commands, its
        # entity view...): scramble every seat field at the other seat, but for the champion slots the ladder rules
        # public, read here through the enemy.ability.*.true aliases
        other = 1 - seat
        keep = {"own.ability.champion", "own.ability.cooldown_ms", "own.ability.charges", "own.ability.state"}
        for name, f in self.reg.fields.items():
            if f.size == 0 or f.tag != "seat" or name in keep:
                continue
            per = f.size // 2
            off = f.offset + other * per
            block[0, off:off + per] = rng.integers(-1, 60, per)
        # the slot state: swap Ready and NotEnoughElixir (the one thing the enemy's elixir changes in it)
        f = self.reg.field("own.ability.state")
        sub = block[0, f.offset:f.offset + f.size].reshape(f.shape)
        sub[other] = np.where(sub[other] == RC.AB_READY, RC.AB_NOELIXIR, np.where(sub[other] == RC.AB_NOELIXIR, RC.AB_READY, sub[other]))
        fake = self.reg.view(block, bot.reads())
        saved = bot.mem
        import copy
        bot.mem = copy.deepcopy(saved)
        try:
            b2, _, _ = bot.encode(fake, seat, 0)
        finally:
            bot.mem = saved
        st["audit"]["checked"] += 1
        same = all(np.array_equal(real[k], b2[k]) for k in real)
        if not same:
            st["audit"]["diff"] += 1
            if len(st["audit"]["examples"]) < 3:
                st["audit"]["examples"].append([k for k in real if not np.array_equal(real[k], b2[k])])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("smoke", "audit", "determinism"))
    ap.add_argument("--install", required=True); ap.add_argument("--tables", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=4); ap.add_argument("--cell-mask", default="crforge")
    a = ap.parse_args()
    pool = json.load(open(HERE / "season_decks.json"))
    r = Runner(a)
    decks = pick_decks(pool, max(2, a.games))
    out = {"mode": a.mode, "adapter": RC.ADAPTER_VERSION, "data_version": r.v.data_version, "unmapped_units": r.static.unmapped_units,
           "cell_mask": a.cell_mask, "games": []}
    t0 = time.time()
    if a.mode == "smoke":
        for g in range(a.games):
            d_rf, d_op = decks[g % len(decks)], decks[(g + 1) % len(decks)]
            for agents, d0, d1 in ((["rf", "scripted"], d_rf, d_op), (["scripted", "rf"], d_op, d_rf)):
                out["games"].append(r.play(d0, d1, agents, seed=7000 + g, cell_mask=a.cell_mask)); show(out["games"][-1])
        for g in range(a.games // 2):
            d0, d1 = decks[g % len(decks)], decks[(g + 2) % len(decks)]
            out["games"].append(r.play(d0, d1, ["rf", "rf"], seed=8000 + g, cell_mask=a.cell_mask)); show(out["games"][-1])
    elif a.mode == "audit":
        for g in range(a.games):
            out["games"].append(r.play(decks[g % len(decks)], decks[(g + 1) % len(decks)], ["rf", "rf"], seed=9000 + g, audit=True)); show(out["games"][-1])
    else:
        for g in range(a.games):
            x = r.play(decks[g % len(decks)], decks[(g + 1) % len(decks)], ["rf", "rf"], seed=9500 + g)
            y = r.play(decks[g % len(decks)], decks[(g + 1) % len(decks)], ["rf", "rf"], seed=9500 + g)
            out["games"].append({"seed": 9500 + g, "same_actions": x["actions"] == y["actions"], "tick": [x["tick"], y["tick"]],
                                 "winner": [x["winner"], y["winner"]], "plays": x["plays"]}); print(json.dumps(out["games"][-1]), flush=True)
    out["wall_s"] = round(time.time() - t0, 1)
    json.dump(out, open(a.out, "w"), indent=1, default=str)
    r.v.close()


def show(g):
    print(json.dumps({k: g[k] for k in g if k not in ("actions", "adapter_stats")}), flush=True)
    for st in g["adapter_stats"]:
        if st:
            print("   adapter", json.dumps(st), flush=True)


if __name__ == "__main__":
    main()
