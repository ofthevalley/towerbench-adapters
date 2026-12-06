"""cr-rl-public on human replays (IL_Replay labelled into crforge rows, 16.635.8, the sub-standard dataset): the
input-fidelity proxy (no home-pipeline featurizer can run: the author's engine crx is private).

For every decision row of each seat (tick order), the adapter builds the model's observation and runs the network
with its LSTM state carried, the human's action standing in for the model's (so history, pending and last-play
fields are the ones the model would have built). At each human play it scores:
  - log p(card): the human's hand slot under policy_logits (card mask as the adapter builds it);
  - log p(tile | card): the human's tile among crforge's legal tiles, unmasked, and under the author's own table;
  - own-half placement mass for troop cards;
and p(no-op) at sampled waits. Frames: "world" (the adapter: battle coordinates, the author's view rule) and
"seat" (crforge's seat frame used as the view, x not mirrored on seat 0).

Usage: python human_replays.py --dataset DIR --battles N --out OUT.json [--device cuda]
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
import crrl_crforge as CR  # noqa: E402


def lsm(z):
    z = np.asarray(z, np.float64)
    z = np.where(z < -1e8, -np.inf, z)
    m = np.max(z[np.isfinite(z)])
    return z - m - np.log(np.exp(np.clip(z - m, -745, 0)).sum())


def main():
    import torch
    ap = argparse.ArgumentParser()
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--tables", required=True)
    ap.add_argument("--battles", type=int, default=20)
    ap.add_argument("--offset", type=int, default=0)
    ap.add_argument("--frames", nargs="+", default=["world", "seat"])
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--wait-share", type=float, default=0.05)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    ds = Path(a.dataset)
    meta = json.loads((ds / "metadata.json").read_text())
    L = CR.Layout(meta["schema"], meta["vocabulary"]["names"])
    buffs = meta.get("buff_names") or meta["schema"].get("buff_names") or meta.get("vocabulary", {}).get("buff_names") or []
    net, cfg = CR.load_model(device=a.device)
    S = CR.Static(L, buffs, a.tables, net=net, cfg=cfg, device=a.device)
    files = sorted((ds / "battles").glob("*.npz"))[a.offset:a.offset + a.battles]
    rng = np.random.default_rng(0)
    res = {fr: [] for fr in a.frames}
    waits = {fr: [] for fr in a.frames}
    stats = {fr: {} for fr in a.frames}
    cuda = a.device.startswith("cuda")
    t0 = time.time()
    for bi, f in enumerate(files):
        z = np.load(f)
        H, A, M = z["header"], z["actions"], z["masks"]
        off, ent = z["offsets"], z["entities"]
        for fr in a.frames:
            for seat in (0, 1):
                rows = np.flatnonzero(z["seats"] == seat)
                rows = rows[np.argsort(z["ticks"][rows], kind="stable")]
                ad = CR.SeatAdapter(S, frame=fr)
                ad.p = seat
                for r in rows:
                    h = H[r]
                    ents = ent[off[r]:off[r + 1]]
                    if L.one(h, "result") != 0:
                        break
                    mask = np.unpackbits(M[r], count=L.first_ability + 2).astype(bool)
                    act = int(A[r])
                    tick = L.one(h, "tick")
                    try:
                        o, hand, abil, st = ad.build(h, ents, mask)
                    except Exception as e:  # noqa: BLE001
                        res[fr].append({"error": f"{type(e).__name__}: {e}"[:200], "battle": f.stem, "tick": tick})
                        break
                    ot = ad._tensors(o)
                    if ad.state is None:
                        ad.state = net.init_state(1, a.device)
                    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                        out, (hh, cc) = net(ot, ad.state)
                        ad.state = (hh.float(), cc.float())
                        pol = net.policy_logits(out["card"].float())[0].double().cpu().numpy()
                    lp = lsm(pol)
                    if act == 0 and o["card_mask"][1:].any() and rng.random() < a.wait_share:
                        waits[fr].append(float(np.exp(lp[0])))
                    if 0 < act < L.first_ability:
                        s, tile = divmod(act - 1, 576)
                        rr, cc_ = divmod(tile, 18)
                        cell = rr * 18 + (17 - cc_ if (seat == 0 and ad.mirror0) else cc_)
                        rec = {"battle": f.stem, "seat": seat, "tick": tick, "card": hand[s], "p_noop": float(np.exp(lp[0]))}
                        if o["card_mask"][1 + s]:
                            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.float16, enabled=cuda):
                                pl = net.place_logits(out, torch.tensor([1 + s], device=a.device))[0].float().double().cpu().numpy()
                            seat_open = mask[1 + s * 576: 1 + (s + 1) * 576]
                            legal = np.array([seat_open[ad.seat_tile_of_cell(c)] for c in range(576)])
                            am = S.author_flat[S.author_card_cls[S.T.card_id(hand[s])], seat, st]
                            plays = lp[1:5][o["card_mask"][1:5]]
                            rec.update(logp_card=float(lp[1 + s] - np.logaddexp.reduce(plays)),
                                       logp_tile=float(lsm(np.where(legal, pl, -np.inf))[cell]),
                                       logp_tile_unmasked=float(lsm(pl)[cell]),
                                       logp_tile_author=float(lsm(np.where(am, pl, -np.inf))[cell]) if am[cell] else None,
                                       legal_tiles=int(legal.sum()), author_tiles=int(am.sum()),
                                       author_legal_agree=float((am == legal).mean()),
                                       own_half_mass=float(np.exp(lsm(pl))[:15 * 18].sum()))
                        else:
                            rec["closed"] = True
                        res[fr].append(rec)
                        ad.last_given = ("play", hand[s], cell, None)
                    elif act >= L.first_ability:
                        k = act - L.first_ability
                        uid = L.many(h, "ability_unit")[k]
                        ad.last_given = ("ability", None, -1, uid)
                for kk, v in ad.stats.items():
                    if isinstance(v, (int, float)):
                        stats[fr][kk] = stats[fr].get(kk, 0) + v
        print(f"battle {bi + 1}: {time.time() - t0:.0f} s", {fr: len(v) for fr, v in res.items()}, flush=True)
    summ = {}
    for fr in a.frames:
        ok = [r for r in res[fr] if "logp_card" in r]
        troops = [r for r in ok if r["legal_tiles"] < 400]
        auth = [r["logp_tile_author"] for r in ok if r["logp_tile_author"] is not None]
        summ[fr] = {"plays": len(ok), "closed": sum(r.get("closed", False) for r in res[fr]),
                    "errors": [r for r in res[fr] if "error" in r][:5],
                    "mean_logp_card": float(np.mean([r["logp_card"] for r in ok])),
                    "mean_logp_tile": float(np.mean([r["logp_tile"] for r in ok])),
                    "mean_logp_tile_unmasked": float(np.mean([r["logp_tile_unmasked"] for r in ok])),
                    "mean_logp_tile_author_mask": float(np.mean(auth)) if auth else None,
                    "human_tile_outside_author_mask": sum(r["logp_tile_author"] is None for r in ok),
                    "author_vs_crforge_tile_agreement": float(np.mean([r["author_legal_agree"] for r in ok])),
                    "troop_plays": len(troops),
                    "troop_mean_logp_tile": float(np.mean([r["logp_tile"] for r in troops])) if troops else None,
                    "troop_own_half_mass": float(np.mean([r["own_half_mass"] for r in troops])) if troops else None,
                    "mean_p_noop_at_plays": float(np.mean([r["p_noop"] for r in res[fr] if "p_noop" in r])),
                    "mean_p_noop_at_waits": float(np.mean(waits[fr])) if waits[fr] else None,
                    "waits_sampled": len(waits[fr]), "adapter_stats": stats[fr]}
    # paired per play (world - seat)
    if "world" in a.frames and "seat" in a.frames:
        key = lambda r: (r["battle"], r["seat"], r["tick"])  # noqa: E731
        w = {key(r): r for r in res["world"] if "logp_tile" in r}
        d = [w[key(r)]["logp_tile"] - r["logp_tile"] for r in res["seat"] if "logp_tile" in r and key(r) in w]
        dc = [w[key(r)]["logp_card"] - r["logp_card"] for r in res["seat"] if "logp_card" in r and key(r) in w]
        summ["paired_world_minus_seat"] = {"n": len(d), "tile_mean": float(np.mean(d)), "tile_se": float(np.std(d) / np.sqrt(len(d))),
                                           "card_mean": float(np.mean(dc)), "card_se": float(np.std(dc) / np.sqrt(len(dc)))}
    print(json.dumps(summ, indent=1, default=str))
    Path(a.out).write_text(json.dumps({"summary": summ, "plays": res}, default=str))


if __name__ == "__main__":
    main()
