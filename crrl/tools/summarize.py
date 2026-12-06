"""Summarize run_games.py outputs: per file, the cr-rl side's W-L-D, crowns, illegal actions, bot errors, late
decisions, latency (all timed decisions pooled: mean, p95 of game p95s, max), plays and adapter counters.
Usage: python summarize.py out/*.jsonl"""
import json
import sys

import numpy as np

for f in sys.argv[1:]:
    recs = [json.loads(x) for x in open(f) if x.strip()]
    if not recs:
        continue
    w = l = d = 0
    cf = ca = ill = err = late = dec = 0
    means, p95s, maxs, plays, ticks = [], [], [], [], []
    extra = {}
    msgs = []
    for r in recs:
        me = 0 if r["seats"][0].startswith(("spec-crrl", "crrl")) else 1
        if r["result"] == f"seat{me}":
            w += 1
        elif r["result"] == "draw":
            d += 1
        else:
            l += 1
        cf += r["crowns"][me]
        ca += r["crowns"][1 - me]
        ill += r["illegal"][me]
        err += r["bot_errors"][me]
        late += r["late"][me]
        dec += r["decisions"][me]
        lat = r["latency_ms"][me]
        if lat["mean"] is not None:
            means.append((lat["mean"], r["decisions"][me]))
            p95s.append(lat["p95"])
            maxs.append(lat["max"])
        bs = r["bot_stats"][me] or {}
        plays.append(bs.get("given_plays", 0))
        ticks.append(r["end_tick"])
        for k in ("hp_from_max", "unknown_units", "author_mask_outside_mass", "author_mask_calls", "author_cardmask_diff",
                  "refused", "abilities", "ab_slot_closed", "audit_calls", "audit_input_diff", "audit_action_diff"):
            if k in bs:
                extra[k] = extra.get(k, 0) + bs[k]
        msgs += r["error_msgs"][:1]
    n = len(recs)
    mean = sum(m * k for m, k in means) / max(1, sum(k for _, k in means))
    out = {"file": f, "games": n, "W-L-D": f"{w}-{l}-{d}", "crowns_for_per_game": round(cf / n, 2),
           "crowns_against_per_game": round(ca / n, 2), "illegal": ill, "bot_errors": err, "late": late,
           "timed_decisions": dec, "latency_ms_mean": round(mean, 2),
           "latency_ms_p95_median_game": round(float(np.median(p95s)), 2) if p95s else None,
           "latency_ms_p95_worst_game": round(float(np.max(p95s)), 2) if p95s else None,
           "latency_ms_max": round(float(np.max(maxs)), 2) if maxs else None,
           "plays_per_min": round(float(np.sum(plays) / (np.sum(ticks) / 1200)), 2),
           "faults": sum(r["fault"] is not None for r in recs), "hardware": recs[0]["hardware"], "counters": extra,
           "error_msgs": msgs[:3]}
    if "author_mask_calls" in extra and extra["author_mask_calls"]:
        out["author_mask_mean_mass_outside_crforge"] = round(extra["author_mask_outside_mass"] / extra["author_mask_calls"], 4)
    print(json.dumps(out))
