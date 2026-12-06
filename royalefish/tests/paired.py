"""Paired test: the adapter's RoyaleFish input from crforge against RoyaleFish's own input from RoyaleSim.

Both engines play the same scripted battle: the same decks and forms at level 11, 20-tick command delay, a step of
10 ticks (RoyaleFish's decision interval), and the same commands on the same ticks, each in the side's own frame.
A command is given only when both engines hold the card in hand and both can afford it (their hand orders differ),
so the two battles stay as close as two engines allow. At every step, for both seats, the input RoyaleFish's runner
builds from RoyaleSim (play.py's league encode, copied below unchanged) is compared field by field with the input
the adapter builds from crforge's fair view.

Engines differ (crforge holds the game's recorded battles tick by tick, RoyaleSim does not), so positions and hit
points drift apart as units fight. The report separates:
- the header (G), the hand rows (H), the masks (A, S, R, X) and the history rows (M): compared at every step;
- entity rows at first sight: a unit compared on the first step both engines show it (spawn position, hit points,
  card, unit type, flags), where a mapping error shows and engine drift does not yet;
- all entity rows: matched by (card, unit type, side, form) multiset, positions within a tolerance.
Usage: python paired.py --install ... --tables ... --out paired.json [--games 6]
"""
from __future__ import annotations

import argparse
import collections
import json
import os
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import rf_crforge as RC  # noqa: E402
from rf_crforge import P  # noqa: E402

RF = str(RC.RF)
sys.path[:0] = [RF + "/training"]
import rl_env  # noqa: E402
import royalesim  # noqa: E402
from crforge_env import LadderConfig, VectorBattle  # noqa: E402
from crforge_env.fields import Registry  # noqa: E402

EF = {n: i for i, n in enumerate(royalesim.ENTITY_FIELDS)}
SUB = royalesim.SUBTILE_PER_MILLITILE
LAND = 20
CAT = {r[0]: r for r in json.loads(royalesim.Battle(card_names=None, slot_of_k=[[0, 1, 2]] * 2).catalogue_json())}
G_NAMES = (["elixir", "tick", "overtime", "tower_king_me", "tower_p1_me", "tower_p2_me", "tower_king_op", "tower_p1_op",
            "tower_p2_op", "rate"] + [f"btn{k}_{w}_me" for k in range(3) for w in ("ok", "active", "cost")]
           + [f"btn{k}_{w}_op" for k in range(3) for w in ("avail", "active")])
E_NAMES = ["card", "unit_type", "form", "mine", "x", "y", "hp_frac", "log_maxhp", "flying", "deploying", "attacking", "tower",
           "stunned", "knockback", "shield", "charged", "buffs", "ab_windup", "ab_active", "spell"]


def rs_encode(b, team):
    """RoyaleFish's runner encode (rf_eval/play.py, from RoyaleFish training/league.py worker.encode), unchanged."""
    st = b.state; ents = []
    for e in st['entities']:
        x, y = e[EF['x']] // SUB, e[EF['y']] // SUB; tm = e[EF['team']]
        if team == 1: x, y, tm = 18000 - x, 32000 - y, 1 - tm
        ents.append((e[EF['uid']], tm, e[EF['kind']], e[EF['card_id']], x, y, e[EF['hp']], e[EF['max_hp']], e[EF['flying']], e[EF['deploy_ticks']], e[EF['stun_ticks']], e[EF['knockback_ticks']], e[EF['attack_phase']], e[EF['status_flags']] or 0, e[EF['unit_type']], e[EF['shield']] or 0, e[EF['charge']] or 0, len(e[EF['buffs']] or ())))
    spells = []
    for s in st['spells']:
        ax, ay, tm = s[5] // SUB, s[6] // SUB, s[0]
        if team == 1: ax, ay, tm = 18000 - ax, 32000 - ay, 1 - tm
        spells.append((tm, s[1], ax, ay, s[7]))
    pl = [(p['elixir_milli'], tuple(p['hand']), p['next_card'], tuple(p['tower_hp']), tuple(map(tuple, p['evo'])), tuple(map(tuple, p['abilities']))) for p in st['players']]
    if team == 1: pl = pl[::-1]
    now = st['tick'] + LAND
    E, G, hand, buttons, ready = P.encode({'tick': now, 'ents': ents, 'spells': spells, 'players': pl, 'overtime': st['overtime'], 'rate': st['elixir_rate']}, b.names)
    fm = dict(zip(b.decks[team], b.forms[team])); H = np.zeros((8, 3), np.int16)
    for k, h in enumerate(hand):
        nm = P.VOCAB[h[0]] if h[0] else None; H[k] = [h[0], h[1] if h[1] is not None else (2 if fm.get(nm) == 2 else 0), h[2]]
    for k, x in enumerate(buttons): H[5 + k] = [x[0], x[1], 0]
    rows = []
    for (tk, tm, nm, f, x, y) in b.history[-160:]:
        land = tk + LAND; mine = tm == team
        if not mine and land > now - LAND: continue
        mx, my = (18000 - x, 32000 - y) if team == 1 else (x, y); rows.append((P.VID.get(nm, 3), f, 1.0 if mine else 0.0, mx / 18000, my / 32000, (now - land) / 600, 1.0))
    M = np.array(rows, np.float16).reshape(-1, 7); me = pl[0]; idx = list(me[1])[:4]; cost = st['players'][team]['hand_costs']
    A = [(k < len(cost) and cost[k] * 1000 <= me[0]) for k in range(4)]; S = [(k < len(idx) and CAT[b.names[idx[k]]][1] in (2, 4, 5)) for k in range(4)]
    X = any(A) and st['players'][team]['elixir_milli'] >= 10000 and not any(h[1] == team for h in b.history)
    return {'E': E, 'G': G, 'H': H, 'M': M, 'R': ready, 'A': np.array(A), 'S': np.array(S), 'X': X}


class Tally:
    def __init__(self):
        self.c = collections.defaultdict(lambda: collections.Counter())
        self.ex = collections.defaultdict(list)

    def add(self, field, ok, example=None, tol=False):
        self.c[field]["exact" if ok is True else "tol" if ok == "tol" else "diff"] += 1
        if ok is not True and ok != "tol" and example is not None and len(self.ex[field]) < 6:
            self.ex[field].append(example)

    def report(self):
        return {f: dict(c, examples=self.ex.get(f, [])) for f, c in sorted(self.c.items())}


def compare(rs, ad, tick, seat, T: Tally, fresh_keys, seen_rs, seen_ad):
    G0, G1 = rs["G"], ad["G"][0]
    for i, n in enumerate(G_NAMES):
        a, b = float(G0[i]), float(G1[i])
        T.add("G." + n, abs(a - b) < 1e-6 or ("tol" if abs(a - b) <= 0.02 * max(1e-9, abs(a)) else False), (tick, seat, a, b))
    H0, H1 = rs["H"], ad["H"][0]
    for r in range(8):
        T.add(f"H.row{r}", bool((H0[r] == H1[r]).all()), (tick, seat, H0[r].tolist(), H1[r].tolist()))
    for k in ("A", "S"):
        T.add(k, bool((np.asarray(rs[k]) == ad[k][0]).all()), (tick, seat, np.asarray(rs[k]).tolist(), ad[k][0].tolist()))
    T.add("X", bool(rs["X"]) == bool(ad["X"][0]), (tick, seat, bool(rs["X"]), bool(ad["X"][0])))
    T.add("R", int(rs["R"]) == int(ad["R"][0]), (tick, seat, int(rs["R"]), int(ad["R"][0])))
    M0 = rs["M"].astype(np.float32); M1 = ad["M"][0][ad["M"][0][:, 6] > 0].astype(np.float32)
    T.add("M.count", len(M0) == len(M1), (tick, seat, len(M0), len(M1)))
    if len(M0) == len(M1):
        for c, n in enumerate(["card", "form", "mine", "x", "y", "age", "valid"]):
            ok = bool(np.allclose(M0[:, c], M1[:, c], atol=1e-3))
            T.add("M." + n, ok, (tick, seat, M0[:, c].tolist()[-4:], M1[:, c].tolist()[-4:]))
    # entity rows: group by (card, unit type, mine, form, spell)
    E0 = rs["E"].astype(np.float32); E1 = ad["E"][0][: int(ad["N"][0])].astype(np.float32)
    key = lambda r: (int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[19]))  # noqa: E731
    g0, g1 = collections.defaultdict(list), collections.defaultdict(list)
    for r in E0: g0[key(r)].append(r)
    for r in E1: g1[key(r)].append(r)
    for k in set(g0) | set(g1):
        a, b = g0.get(k, []), g1.get(k, [])
        nm = f"{P.VOCAB[k[0]] if k[0] < len(P.VOCAB) else k[0]}/ut{k[1]}/f{k[2]}/{'me' if k[3] else 'op'}/{'spell' if k[4] else 'ent'}"
        T.add("E.count", len(a) == len(b), (tick, seat, nm, len(a), len(b)))
        if len(a) != len(b):
            T.add("E.count_by_kind:" + nm, False, (tick, seat, len(a), len(b)))
        # pair by nearest position
        used = set()
        for ra in a:
            best, bd = None, 1e9
            for j, rb in enumerate(b):
                if j in used: continue
                d = abs(ra[4] - rb[4]) * 18000 + abs(ra[5] - rb[5]) * 32000
                if d < bd: best, bd = j, d
            if best is None: continue
            used.add(best); rb = b[best]
            fresh = k in fresh_keys
            for c in range(4, 20):
                n = E_NAMES[c]
                if c in (4, 5):
                    du = abs(ra[c] - rb[c]) * (18000 if c == 4 else 32000)
                    ok = True if du < 1 else "tol" if du <= 300 else False
                else:
                    ok = True if abs(ra[c] - rb[c]) < 2e-3 else "tol" if abs(ra[c] - rb[c]) <= 0.03 else False
                T.add("E." + n, ok, (tick, seat, nm, float(ra[c]), float(rb[c])))
                if fresh:
                    T.add("E_first_sight." + n, ok, (tick, seat, nm, float(ra[c]), float(rb[c])))


def hand_names_rs(b, team):
    p = b.state["players"][team]
    return [b.names[h] for h in p["hand"][:4]], p["hand_costs"][:4], p["elixir_milli"]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", required=True); ap.add_argument("--tables", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=6); ap.add_argument("--ticks", type=int, default=3000)
    a = ap.parse_args()
    pool = json.load(open(HERE.parent / "season_decks.json"))
    rng = random.Random(2026)
    v = VectorBattle(1, 1, install=a.install, tables=a.tables, fields=True,
                     config=LadderConfig(decision_ticks=10, level=11, tower_level=11, mask_version=2, arena="Arena1"),
                     jvm_args=["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-Xmx1g"])
    v.set_autoreset(False)
    reg = Registry.from_metadata(v.metadata["fields"])
    static = RC.Static(v.vocabulary, v.buff_names, a.tables)
    T = Tally()
    log = {"games": [], "unmapped_units": static.unmapped_units}
    s = v.schema
    for g in range(a.games):
        d0, d1 = rng.sample(pool, 2)
        seed = 5000 + g
        b = rl_env.Battle(seed, deck0=d0["d"], deck1=d1["d"], forms0=d0["f"], forms1=d1["f"], level=11)
        fl = lambda f: [1 if x == 1 else 2 if x == 2 else 0 for x in f]  # noqa: E731
        v.reset([seed], [d0["d"]], [d1["d"]], slots0=[fl(d0["f"])], slots1=[fl(d1["f"])])
        view = reg.view(v.fields, RC.READS + RC.ENEMY_ABILITY_READS + ("own.pending.x", "own.pending.y", "own.elixir"))
        ads = [RC.RoyaleFishAdapter(static, None, seed=seat) for seat in (0, 1)]
        for ad in ads: ad.view_ticks = 10
        first = {}
        given = [0, 0]; skipped = [0, 0]
        prng = random.Random(seed)
        tick = 0
        fresh_by_seat = [set(), set()]
        while not b.done and not v.dones[0] and tick < a.ticks:
            tick = int(view["game.tick"][0])
            assert tick == b.tick, (tick, b.tick)
            for seat in (0, 1):
                ads[seat].update_memory(view, seat)
                rs = rs_encode(b, seat)
                ad, _, _ = ads[seat].encode(view, seat)
                # units new in both this step (the first-sight set): their keys
                kk = set()
                for r in ad["E"][0][: int(ad["N"][0])]:
                    kk.add((int(r[0]), int(r[1]), int(r[2]), int(r[3]), int(r[19])))
                fresh = kk - fresh_by_seat[seat]
                fresh_by_seat[seat] |= kk
                compare(rs, ad, tick, seat, T, fresh, None, None)
            # the scripted commands: same card, same tile, both engines
            acts_rs, acts_crf = {}, np.zeros((1, 2), np.int32)
            for seat in (0, 1):
                if prng.random() > 0.18:
                    continue
                hn, hc, el = hand_names_rs(b, seat)
                if b.state["players"][seat]["pending"] or int(view["own.pending.count"][0, seat]) > 0:
                    continue
                ch = [static.vocab[c] if c >= 0 else None for c in view["own.hand.card"][0, seat]]
                both = [n for n in hn if n in ch and CAT[n][2] * 1000 <= el and int(view["own.elixir"][0, seat]) >= CAT[n][2] * 10000]
                if not both:
                    skipped[seat] += 1; continue
                n = prng.choice(both)
                k_rs, k_crf = hn.index(n), ch.index(n)
                m = v.masks[0, seat][1 + k_crf * 576: 1 + (k_crf + 1) * 576].astype(bool)
                far = CAT[n][1] in (2, 4, 5)
                cells = [c for c in np.flatnonzero(m) if far or c // 18 < 15]
                if not cells:
                    skipped[seat] += 1; continue
                cell = int(prng.choice(cells))
                cx, cy = cell % 18, cell // 18
                acts_rs[seat] = (k_rs, cx, cy)
                acts_crf[0, seat] = 1 + k_crf * 576 + cell
                ads[seat].mem.tentative = (tick, n, int(view["own.hand.form"][0, seat, k_crf]), cx * 1000 + 500, cy * 1000 + 500)
                given[seat] += 1
            b.step(acts_rs); b.take_reward(0); b.take_reward(1)
            v.step(acts_crf)
        info = v.info(0)
        log["games"].append({"seed": seed, "decks": [d0, d1], "ticks": tick, "given": given, "skipped": skipped,
                             "crf": {k: info[k] for k in ("winner", "crowns_0", "crowns_1", "illegal_0", "illegal_1", "not_modelled", "fault")},
                             "rs": {"winner": b.winner, "tick": b.tick},
                             "adapter_unmapped": [ad.stats["unmapped_rows"] for ad in ads], "adapter_unknown_cards": [ad.stats["unknown_cards"] for ad in ads]})
        print(json.dumps(log["games"][-1]), flush=True)
    log["fields"] = T.report()
    json.dump(log, open(a.out, "w"), indent=1, default=str)
    for f, c in log["fields"].items():
        print(f"{f:40s} exact {c.get('exact', 0):6d} tol {c.get('tol', 0):6d} diff {c.get('diff', 0):6d}")
    v.close()


if __name__ == "__main__":
    main()
