"""TowerBench spec_v0 §8.4 checks for the Buttercup adapter.

  roundtrip   (pure) every model tile -> crforge tile -> history point -> model tile, all frames; and (live, in the
              audit games) every play the adapter gives is open in the mask, accepted (last_refusal 0), and its
              waiting command carries the centre of the seat tile the model chose
  audit       hidden-information / read-set audit: a second adapter is fed the same views with every header field
              and entity column the adapter does not read scrambled (enemy_elixir, enemy evolution counts, crowns,
              tower rows, refill timers, targets, buffs, timers, ...), each decision; its model input must be
              bit-identical to the real one and its actions equal (same generator seed)
  symmetry    seat symmetry: both seats hold the same deck; seat 0 is Buttercup, seat 1 copies its plays (same card,
              same tile of its own frame, same tick) while it can; both seats' model inputs are compared at every
              decision until the battle stops being symmetric
  determinism run with tests in run_games (same games twice): see NOTES.md

Usage: python -I checks.py {roundtrip,audit,symmetry} --out out/x.json [--games N]
"""
from __future__ import annotations

import argparse
import copy
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
# Paths. TOWERBENCH_ROOT is the folder holding RoyaleLadder/ (TowerBench's eval code and deck pool) and
# crforge_eval/ (the crforge and clash-ai checkouts and crforge's table cache); default: the folder above the one
# holding this adapters repository.
# CRF_INSTALL and CRF_TABLES override crforge's install and table folders.
ROOT = Path(os.environ.get("TOWERBENCH_ROOT", HERE.parents[3]))
for p in (HERE.parent, ROOT / "RoyaleLadder/eval", ROOT / "crforge_eval/crforge/python"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))
import bc_crforge as BC  # noqa: E402

INSTALL = os.environ.get("CRF_INSTALL") or str(ROOT / "crforge_eval/crforge/env/build/install/env")
TABLES = os.environ.get("CRF_TABLES") or str(ROOT / "crforge_eval/cache/tables/16.635.8")
POOL = ROOT / "RoyaleLadder/eval/pool/decks.json"

# What the adapter reads (bc_crforge.SeatAdapter.observe/build/ability_slot); everything else is scrambled
READ_HEADER = {"tick", "result", "elixir", "elixir_reserved", "full_bar_ms", "last_refusal", "deck", "deck_slot",
               "hand_card", "hand_pending", "queue", "ability_champion", "entity_count", "enemy_play_count",
               "enemy_play_card", "enemy_play_form", "enemy_play_ticks", "enemy_play_flags", "enemy_play_x",
               "enemy_play_y"}
READ_ENTITY = {"id", "kind", "side", "row", "x", "y", "hp", "max_hp", "flags", "level", "ability_ticks"}
ENC_KEYS = None


def tile_roundtrip():
    from live_bot.recurrent_policy_v2 import TensorizerV2
    out = {}
    for fr in BC.FRAMES:
        S = BC.Static.__new__(BC.Static)
        S.flip_y, S.mirror_x = BC.FRAMES[fr]
        r, c = np.divmod(np.arange(576), 18)
        mr = 31 - r if S.flip_y else r
        mc = 17 - c if S.mirror_x else c
        S.model_of_seat_tile = (mr * 18 + mc).astype(np.int64)
        S.seat_of_model_tile = np.empty(576, np.int64)
        S.seat_of_model_tile[S.model_of_seat_tile] = np.arange(576)
        bad = 0
        for t in range(576):
            st = int(S.seat_of_model_tile[t])
            rr, cc = divmod(st, 18)
            x, y = BC.Static.point(S, cc * 1000 + 500, rr * 1000 + 500)
            if TensorizerV2.cell(x / 18000, y / 32000) != t:
                bad += 1
        out[fr] = {"tiles": 576, "mismatches": bad}
    return out


def vector(n=1):
    from towerbench.runner import make_vector
    return make_vector(n, INSTALL, TABLES, False, ["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-Xmx1g"])


def decks(n, seed):
    from towerbench.runner import deck_setup  # noqa: F401
    pool = json.loads(POOL.read_text())["decks"]
    rng = np.random.default_rng(seed)
    return [pool[i] for i in rng.choice(len(pool), size=n, replace=False)]


def reset(v, seed, d0, d1):
    from towerbench.runner import deck_setup
    a, b = deck_setup(v, d0), deck_setup(v, d1)
    v.reset([seed], [a[0]], [b[0]], [a[1]], [b[1]], [a[2]], [b[2]])


def scramble(h, ents, L, rng):
    h2, e2 = h.copy(), ents.copy()
    for name, idx in L.h.items():
        if name not in READ_HEADER:
            h2[list(idx)] = rng.integers(-5, 100000, len(idx))
    for name, i in L.e.items():
        if name not in READ_ENTITY:
            e2[:, i] = rng.integers(-5, 100000, len(e2))
    return h2, e2


HAND_KEYS = ("own", "hand_ids", "next_id", "positions")


def canonical(enc):
    """The encoding with the entity rows sorted (the model pools them: mean, max and a grid scatter)."""
    out = dict(enc)
    m = np.asarray(enc["node_mask"], bool)
    rows = np.concatenate([np.asarray(enc["node_ids"])[m, None].astype(np.float64),
                           np.asarray(enc["cells"])[m, None].astype(np.float64),
                           np.asarray(enc["nodes"])[m].astype(np.float64)], 1)
    rows = rows[np.lexsort(rows.T[::-1])]
    out["node_ids"], out["cells"], out["nodes"] = rows[:, 0], rows[:, 1], rows[:, 2:].astype(np.float32)
    out["node_mask"] = np.ones(len(rows), bool)
    return out


def same(a, b):
    diff = []
    for k in a:
        x, y = np.asarray(a[k]), np.asarray(b[k])
        if x.shape != y.shape or x.tobytes() != y.tobytes():
            diff.append(k)
    return diff


def audit(args):
    from crforge_env import ScriptedBot
    v = vector()
    L = BC.Layout.from_vector(v)
    S = BC.Static(L, frame=args.frame)
    scripted = ScriptedBot()
    scripted.bind(v)
    rep = {"games": [], "decisions": 0, "model_calls": 0, "input_mismatch": 0, "action_mismatch": 0,
           "plays_given": 0, "play_masked": 0, "play_refused": 0, "pending_point_mismatch": 0, "fields_differing": {}}
    for g, (d0, d1) in enumerate(zip(decks(args.games, 11), decks(args.games, 12))):
        seed = 9100 + g
        reset(v, seed, d0, d1)
        bseat = g % 2
        real = BC.SeatAdapter(S, interval_ticks=args.interval, keep_inputs=True)
        twin = BC.SeatAdapter(S, interval_ticks=args.interval, keep_inputs=True)
        rr, rt = np.random.default_rng(seed), np.random.default_rng(seed)
        srng = np.random.default_rng(seed + 1)
        noise = np.random.default_rng(seed + 2)
        expect = None
        while True:
            obs = v.observations[0]
            h, ents = BC.split_obs(obs[bseat], L)
            if expect is not None:       # the play given at the last decision
                s, st, card = expect
                if L.one(h, "last_refusal") != 0:
                    rep["play_refused"] += 1
                else:
                    px, py = L.many(h, "pending_x"), L.many(h, "pending_y")
                    pc = L.many(h, "pending_card")
                    r_, c_ = divmod(st, 18)
                    offs = [max(abs(px[k] - (c_ * 1000 + 500)), abs(py[k] - (r_ * 1000 + 500)))
                            for k in range(len(pc)) if pc[k] == card]
                    ok = bool(offs) and min(offs) <= 500          # spec 8.4.2: within half a tile
                    if offs:
                        rep["pending_max_offset_units"] = max(rep.get("pending_max_offset_units", 0), min(offs))
                        if min(offs) > 0:
                            rep["pending_offset_nonzero"] = rep.get("pending_offset_nonzero", 0) + 1
                    ran = L.many(h, "hand_card")[s] != card or not L.many(h, "hand_pending")[s]
                    if not ok and not ran:
                        rep["pending_point_mismatch"] += 1
                        if len(rep.setdefault("pending_examples", [])) < 8:
                            rep["pending_examples"].append({"card": L.name(card), "tile_centre": [c_ * 1000 + 500, r_ * 1000 + 500],
                                                            "pending": [[L.name(pc[k]), px[k], py[k]] for k in range(len(pc)) if pc[k] >= 0]})
                    else:
                        rep["pending_point_ok"] = rep.get("pending_point_ok", 0) + 1
                expect = None
            mask = v.masks[0, bseat].astype(bool)
            h2, e2 = scramble(h, ents, L, noise)
            n_before = real.stats["model_calls"]
            a = real.act(h, ents, mask, rr)
            b = twin.act(h2, e2, mask, rt)
            rep["decisions"] += 1
            if real.stats["model_calls"] > n_before:
                rep["model_calls"] += 1
                d = same(real.last_input, twin.last_input)
                if d:
                    rep["input_mismatch"] += 1
                    for k in d:
                        rep["fields_differing"][k] = rep["fields_differing"].get(k, 0) + 1
            if a != b:
                rep["action_mismatch"] += 1
            if 0 < a < L.first_ability:
                rep["plays_given"] += 1
                if not mask[a]:
                    rep["play_masked"] += 1
                s, st = divmod(a - 1, 576)
                expect = (s, st, L.many(h, "hand_card")[s])
            acts = np.zeros((1, 2), np.int32)
            acts[0, bseat] = a
            acts[0, 1 - bseat] = int(scripted(obs[1 - bseat], v.masks[0, 1 - bseat], srng))
            v.step(acts)
            if v.dones[0]:
                break
        info = v.infos[0]
        rep["games"].append({"seed": seed, "buttercup_seat": bseat, "decks": [d0["id"], d1["id"]],
                             "winner": int(info[v.schema.info["winner"]]), "stats": dict(real.stats)})
        print(json.dumps(rep["games"][-1]), flush=True)
    v.close()
    return rep


def symmetry(args):
    v = vector()
    L = BC.Layout.from_vector(v)
    S = BC.Static(L, frame=args.frame)
    rep = {"games": []}
    pool = decks(args.games, 21)
    for g, d in enumerate(pool):
        seed = 9300 + g
        reset(v, seed, d, d)
        ads = [BC.SeatAdapter(S, interval_ticks=args.interval, keep_inputs=True) for _ in range(2)]
        rng = np.random.default_rng(seed)
        compared = identical = hand_skipped = 0
        shared_cards, clock = [0, 0], [0, 0]
        first_diff = None
        diff_fields: dict = {}
        symmetric = True
        stop_reason = "battle ended"
        while True:
            obs = v.observations[0]
            hs = [BC.split_obs(obs[s], L) for s in (0, 1)]
            masks = [v.masks[0, s].astype(bool) for s in (0, 1)]
            for s in (0, 1):
                ads[s].observe(*hs[s])
            tick = L.one(hs[0][0], "tick")
            if symmetric and masks[0][1:L.first_ability].any():
                encs = [canonical(S.tensorizer.encode(ads[s].build(hs[s][0], hs[s][1], masks[s])[0]))
                        for s in (0, 1)]
                same_deal = (sorted(L.many(hs[0][0], "hand_card")) == sorted(L.many(hs[1][0], "hand_card"))
                             and L.one(hs[0][0], "next_card") == L.one(hs[1][0], "next_card"))
                if not same_deal:
                    # the frame-dependent parts of the hand fields, for cards both hands hold: their legal tiles;
                    # and the elixir and clock features
                    h0, h1 = list(np.asarray(encs[0]["hand_ids"])), list(np.asarray(encs[1]["hand_ids"]))
                    for i, cid in enumerate(h0):
                        if cid in h1 and cid > 1:
                            j = h1.index(cid)
                            p0, p1 = np.asarray(encs[0]["positions"])[i], np.asarray(encs[1]["positions"])[j]
                            shared_cards[0] += 1
                            shared_cards[1] += int(p0.tobytes() == p1.tobytes())
                    o0, o1 = np.asarray(encs[0]["own"])[:5], np.asarray(encs[1]["own"])[:5]
                    clock[0] += 1
                    clock[1] += int(o0.tobytes() == o1.tobytes())
                    for k in HAND_KEYS:
                        encs[1][k] = encs[0][k]
                    hand_skipped += 1
                d_ = same(encs[0], encs[1])
                compared += 1
                if d_:
                    for k in d_:
                        diff_fields[k] = diff_fields.get(k, 0) + 1
                    if first_diff is None:
                        detail = {}
                        for k in d_:
                            x, y = np.asarray(encs[0][k], np.float64), np.asarray(encs[1][k], np.float64)
                            if x.shape == y.shape:
                                dd = np.abs(x - y)
                                where = np.argwhere(dd > 0)
                                detail[k] = {"max_abs": float(dd.max()), "first_index": where[0].tolist(),
                                             "values": [float(x[tuple(where[0])]), float(y[tuple(where[0])])],
                                             "columns": sorted({int(w[-1]) for w in where})[:12]}
                            else:
                                detail[k] = {"shapes": [list(x.shape), list(y.shape)]}
                        first_diff = {"tick": tick, "fields": d_, "detail": detail}
                else:
                    identical += 1
            a0 = 0
            if tick % args.interval == 0 and (masks[0][1:].any()):
                a0 = ads[0]._decide(hs[0][0], hs[0][1], masks[0], rng, tick)
            a1 = 0
            if a0 and symmetric:
                if a0 >= L.first_ability:
                    a1 = a0 if masks[1][a0] else 0
                else:
                    s0, st = divmod(a0 - 1, 576)
                    card = L.many(hs[0][0], "hand_card")[s0]
                    hand1 = L.many(hs[1][0], "hand_card")
                    if card in hand1 and masks[1][1 + hand1.index(card) * 576 + st]:
                        a1 = 1 + hand1.index(card) * 576 + st
                if a1:
                    ads[1].last_given = (tick, ads[0].last_given[1], ads[0].last_given[2],
                                         ads[0].last_given[3])
                else:
                    symmetric = False
                    stop_reason = f"seat 1 could not copy at tick {tick}"
            v.step(np.array([[a0, a1]], np.int32))
            if v.dones[0]:
                break
            if not symmetric and compared and not args.full:
                break
        rep["games"].append({"seed": seed, "deck": d["id"], "compared": compared, "identical": identical,
                             "hand_fields_skipped_other_deal": hand_skipped,
                             "shared_card_tiles_identical": shared_cards, "elixir_clock_identical": clock,
                             "first_difference": first_diff, "fields_differing": diff_fields,
                             "stopped": stop_reason})
        print(json.dumps(rep["games"][-1]), flush=True)
    v.close()
    return rep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("roundtrip", "audit", "symmetry"))
    ap.add_argument("--out", required=True)
    ap.add_argument("--games", type=int, default=2)
    ap.add_argument("--interval", type=int, default=10)
    ap.add_argument("--frame", default=BC.FRAME)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    BC._import_upstream()
    if a.mode == "roundtrip":
        rep = tile_roundtrip()
    elif a.mode == "audit":
        rep = audit(a)
    else:
        rep = symmetry(a)
    print(json.dumps(rep if a.mode != "audit" else {k: v for k, v in rep.items() if k != "games"}, indent=1))
    Path(a.out).write_text(json.dumps(rep, indent=1))


if __name__ == "__main__":
    main()
