"""Buttercup on human replays (IL_Replay converted to crforge rows, 16.635.8): orientation test and human rates.

Modes:
  rates        human plays per minute and elixir leaked (the same estimator the adapter keeps for its own games),
               over N battles; no model
  orientation  for each human play in N battles, Buttercup's log-probability of the human's card (among the legal
               hand cards) and tile (among the card's legal tiles, and unmasked), the share of the unmasked tile
               distribution on the seat's own half, and the gate's p(play), under each frame hypothesis; plus the
               gate's p(play) on sampled waits

Each seat's rows are fed in tick order through the adapter's own memory (SeatAdapter.observe); the human's action
stands in for the model's (``last_given``), so the history the model sees is the one it would have built.

Usage: python -I human_replays.py MODE --dataset DIR --battles N --out OUT.json [--frames seat flip_y ...]
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bc_crforge as BC  # noqa: E402


NEED = None


def battles(dataset: Path, n: int, offset: int = 0):
    files = sorted((dataset / "battles").glob("*.npz"))[offset:]
    if NEED is None:
        return files[:n]
    meta = json.loads((dataset / "metadata.json").read_text())
    L = BC.Layout(meta["schema"], meta["vocabulary"]["names"])
    vid = L.vocab.index(NEED)
    out = []
    for f in files:
        h = np.load(f)["header"]
        if vid in h[:2, list(L.h["deck"])]:
            out.append(f)
            if len(out) == n:
                break
    return out


def seat_rows(z, seat):
    rows = np.flatnonzero(z["seats"] == seat)
    return rows[np.argsort(z["ticks"][rows], kind="stable")]


def rates(args):
    meta = json.loads((Path(args.dataset) / "metadata.json").read_text())
    L = BC.Layout(meta["schema"], meta["vocabulary"]["names"])
    out = []
    for f in battles(Path(args.dataset), args.battles, args.offset):
        z = np.load(f)
        H, A = z["header"], z["actions"]
        for seat in (0, 1):
            rows = seat_rows(z, seat)
            plays = leak = 0.0
            end = 0
            for r in rows:
                h = H[r]
                if L.one(h, "result") != 0:
                    continue
                end = L.one(h, "tick")
                if 0 < A[r] < L.first_ability:
                    plays += 1
                if L.one(h, "elixir") >= BC.CAP:
                    leak += 5 * 50 * 10.0 / max(1, L.one(h, "full_bar_ms"))
            mins = max(end, 1) * 50 / 60000
            out.append({"battle": f.stem, "seat": seat, "minutes": mins, "plays": plays, "leak": leak})
    a = np.array([[o["plays"] / o["minutes"], o["leak"] / o["minutes"], o["minutes"]] for o in out])
    summ = {"seats": len(out), "plays_per_min_mean": float(a[:, 0].mean()),
            "plays_per_min_median": float(np.median(a[:, 0])),
            "plays_per_min_p10_p90": [float(np.percentile(a[:, 0], 10)), float(np.percentile(a[:, 0], 90))],
            "leak_per_min_mean": float(a[:, 1].mean()), "leak_per_min_median": float(np.median(a[:, 1])),
            "leak_per_min_p10_p90": [float(np.percentile(a[:, 1], 10)), float(np.percentile(a[:, 1], 90))],
            "minutes_mean": float(a[:, 2].mean())}
    print(json.dumps(summ, indent=1))
    Path(args.out).write_text(json.dumps({"summary": summ, "seats": out}))


def orientation(args):
    meta = json.loads((Path(args.dataset) / "metadata.json").read_text())
    L = BC.Layout(meta["schema"], meta["vocabulary"]["names"])
    model, _ = BC.load_model(threads=args.threads)
    statics = {fr: BC.Static(L, model=model, frame=fr, aliases=not args.no_aliases) for fr in args.frames}
    need = L.vocab.index(args.need_card) if args.need_card else None
    rng = np.random.default_rng(0)
    res = {fr: [] for fr in args.frames}
    waits = {fr: [] for fr in args.frames}
    t0 = time.time()
    for bi, f in enumerate(battles(Path(args.dataset), args.battles, args.offset)):
        z = np.load(f)
        H, A, M = z["header"], z["actions"], z["masks"]
        off, ent = z["offsets"], z["entities"]
        for fr, S in statics.items():
            for seat in (0, 1):
                if need is not None and need not in L.many(H[seat_rows(z, seat)[0]], "deck"):
                    continue
                ad = BC.SeatAdapter(S, interval_ticks=5)
                for r in seat_rows(z, seat):
                    h = H[r]
                    ents = ent[off[r]:off[r + 1]]
                    ad.observe(h, ents)
                    if L.one(h, "result") != 0:
                        break
                    a = int(A[r])
                    tick = L.one(h, "tick")
                    mask = np.unpackbits(M[r], count=2307).astype(bool)
                    is_play = 0 < a < L.first_ability
                    sample_wait = a == 0 and mask[1:L.first_ability].any() and rng.random() < args.wait_share
                    if is_play or sample_wait:
                        try:
                            value, filled, slot_of_row, positions = ad.build(h, ents, mask)
                            _, batch, state, gate, cards = ad.forward(value, filled, positions, False)
                        except Exception as e:  # noqa: BLE001
                            res[fr].append({"error": f"{type(e).__name__}: {e}"[:200]})
                            is_play = sample_wait = False
                        else:
                            pg = BC._softmax(gate)
                            if sample_wait:
                                waits[fr].append(float(pg[1]))
                    if is_play:
                        slot, tile = divmod(a - 1, 576)
                        rows_ = [i for i, s in enumerate(slot_of_row) if s == slot]
                        rec = {"battle": f.stem, "seat": seat, "tick": tick, "p_play": float(pg[1])}
                        if rows_:
                            i = rows_[0]
                            pc = BC._softmax(np.where(positions.any(1), cards, -np.inf))
                            tl = ad.tiles(state, batch, i)
                            mt = int(S.model_of_seat_tile[tile])
                            pt = BC._softmax(np.where(positions[i], tl, -np.inf))
                            pu = BC._softmax(tl)
                            own_half = S.model_of_seat_tile[np.arange(576)[np.arange(576) // 18 < 16]]
                            card = filled["own"]["hand"][i]["card"]
                            rec.update(card=card, logp_card=float(np.log(max(pc[i], 1e-12))),
                                       logp_tile=float(np.log(max(pt[mt], 1e-12))),
                                       logp_tile_unmasked=float(np.log(max(pu[mt], 1e-12))),
                                       own_half_mass=float(pu[own_half].sum()),
                                       legal_tiles=int(positions[i].sum()),
                                       spell=bool(positions[i].sum() > 300))
                        else:
                            rec["unmapped"] = True
                        res[fr].append(rec)
                    # the human's action as the adapter's own given action
                    if is_play:
                        slot, tile = divmod(a - 1, 576)
                        nm = ad._own_name(L.name(L.many(h, "hand_card")[slot]))
                        rr, cc = divmod(tile, 18)
                        x, y = S.point(cc * 1000 + 500, rr * 1000 + 500)
                        ad.last_given = (tick, "play_card", nm, {"x": x, "y": y})
                    elif a >= L.first_ability:
                        ad.last_given = (tick, "activate_ability", None, None)
        el = time.time() - t0
        print(f"battle {bi + 1}: {el:.0f} s", {fr: len(v) for fr, v in res.items()}, flush=True)
    summ = {}
    for fr in args.frames:
        ok = [r for r in res[fr] if "logp_card" in r]
        troops = [r for r in ok if not r["spell"]]
        summ[fr] = {"plays": len(ok), "errors": sum("error" in r for r in res[fr]),
                    "unmapped": sum(r.get("unmapped", False) for r in res[fr]),
                    "mean_logp_card": float(np.mean([r["logp_card"] for r in ok])),
                    "mean_logp_tile": float(np.mean([r["logp_tile"] for r in ok])),
                    "mean_logp_tile_unmasked": float(np.mean([r["logp_tile_unmasked"] for r in ok])),
                    "troop_plays": len(troops),
                    "troop_mean_logp_tile": float(np.mean([r["logp_tile"] for r in troops])),
                    "troop_own_half_mass": float(np.mean([r["own_half_mass"] for r in troops])),
                    "mean_p_play_at_plays": float(np.mean([r["p_play"] for r in res[fr] if "p_play" in r])),
                    "mean_p_play_at_waits": float(np.mean(waits[fr])) if waits[fr] else None,
                    "waits_sampled": len(waits[fr])}
        if args.need_card:
            own = args.need_card if args.no_aliases else statics[fr].aliases.get(args.need_card, args.need_card)
            sub = [r for r in ok if r.get("card") == own]
            summ[fr]["need_card_plays"] = len(sub)
            summ[fr]["need_card_mean_logp_card"] = float(np.mean([r["logp_card"] for r in sub])) if sub else None
            summ[fr]["need_card_mean_logp_tile"] = float(np.mean([r["logp_tile"] for r in sub])) if sub else None
            other = [r for r in ok if r.get("card") != own]
            summ[fr]["other_cards_mean_logp_card"] = float(np.mean([r["logp_card"] for r in other])) if other else None
    print(json.dumps(summ, indent=1))
    Path(args.out).write_text(json.dumps({"summary": summ, "plays": res, "waits": waits}))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", choices=("rates", "orientation"))
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--battles", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--out", required=True)
    ap.add_argument("--frames", nargs="+", default=list(BC.FRAMES))
    ap.add_argument("--wait-share", type=float, default=0.02)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--no-aliases", action="store_true")
    ap.add_argument("--need-card", default=None, help="only battles, and seats, whose deck holds this card")
    a = ap.parse_args()
    global NEED
    NEED = a.need_card
    rates(a) if a.mode == "rates" else orientation(a)


if __name__ == "__main__":
    main()
