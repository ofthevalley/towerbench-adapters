"""Smoke games for the Hog 2.6 specialist 2 entry through TowerBench's own runner (``towerbench.runner.play``,
the board's timing, deadline, forfeits and game records), specialist on its fixed deck, opponent decks drawn
from the pool, every pair played twice with the bots (and their decks) swapping seats.

    python -m tests.smoke_hogspec --roster R.json --pool decks.json --spec spec-fl-hog26-s2 --opp crforge-scripted \
        --pairs 10 --seed 1 --out games.jsonl --install ... --tables ...
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np


def summarise(path, spec):
    recs = [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]
    w = l = d = 0
    errors = illegal = late = decisions = 0
    lat_mean_w, p95s, maxes, warm = 0.0, [], [], []
    stats = {}
    for r in recs:
        s = r["seats"].index(spec)
        if r["result"] == "draw":
            d += 1
        elif r["result"] == f"seat{s}":
            w += 1
        else:
            l += 1
        errors += r["bot_errors"][s]
        illegal += r["illegal"][s]
        late += r["late"][s]
        n = r["decisions"][s]
        decisions += n
        lat = r["latency_ms"][s]
        if lat["mean"] is not None:
            lat_mean_w += lat["mean"] * n
            p95s.append(lat["p95"])
            maxes.append(lat["max"])
        warm.append(r["warmup_ms"][s])
        for k, v in (r["bot_stats"][s] or {}).items():
            if isinstance(v, (int, float)) and k not in ("infer_ms", "translate_ms"):
                stats[k] = stats.get(k, 0) + v
    return {"games": len(recs), "spec_wins": w, "spec_losses": l, "draws": d,
            "truncated": sum(r["truncated"] for r in recs), "faults": sum(r["fault"] is not None for r in recs),
            "bot_errors": errors, "illegal": illegal, "late_forfeits": late, "timed_decisions": decisions,
            "latency_ms": {"mean": round(lat_mean_w / max(decisions, 1), 2),
                           "p95_median_of_games": float(np.median(p95s)) if p95s else None,
                           "p95_worst_game": max(p95s) if p95s else None, "max": max(maxes) if maxes else None},
            "warmup_ms_max": max(x for x in warm if x is not None) if any(x is not None for x in warm) else None,
            "spec_counters": stats,
            "wins_by_seat": {str(seat): sum(1 for r in recs if r["seats"][seat] == spec and r["result"] == f"seat{seat}")
                             for seat in (0, 1)},
            "hardware": recs[0]["hardware"] if recs else None}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--roster", required=True)
    ap.add_argument("--pool", required=True)
    ap.add_argument("--spec", default="spec-fl-hog26-s2")
    ap.add_argument("--opp", required=True)
    ap.add_argument("--pairs", type=int, default=10)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--envs", type=int, default=4)
    ap.add_argument("--out", required=True)
    ap.add_argument("--install", required=True)
    ap.add_argument("--tables", required=True)
    a = ap.parse_args()
    from towerbench import runner
    from towerbench.schedule import GameSpec

    roster = json.loads(Path(a.roster).read_text(encoding="utf-8"))
    for p in roster.get("sys_path", []):
        if p not in sys.path:
            sys.path.insert(0, p)
    pool = json.loads(Path(a.pool).read_text(encoding="utf-8"))["decks"]
    spec_deck = int(next(b for b in roster["bots"] if b["id"] == a.spec)["deck"])
    rng = random.Random(a.seed)
    games = []
    for k in range(a.pairs):
        opp_deck = rng.randrange(1, len(pool) + 1)
        seed = rng.randrange(1 << 31)
        m = f"{a.spec}~{a.opp}#{k}"
        games.append(GameSpec("smoke", f"{m}/g0", m, (a.spec, a.opp), seed, (a.spec, a.opp), (spec_deck, opp_deck)))
        games.append(GameSpec("smoke", f"{m}/g1", m, (a.spec, a.opp), seed, (a.opp, a.spec), (opp_deck, spec_deck)))
    res = runner.play(games, roster, pool, a.install, a.tables, a.out, envs=a.envs)
    print(json.dumps({k: v for k, v in res.items() if k != "hardware"}, default=str, indent=1))
    summary = summarise(a.out, a.spec)
    Path(a.out + ".summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
