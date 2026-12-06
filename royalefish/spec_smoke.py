"""Smoke games for the RoyaleFish specialist entries, played by TowerBench's own runner (towerbench.runner.play:
ladder rules, 250 ms deadline enforced, per-decision timing, illegal-action and bot-error counts in each record).

The specialist always holds its own deck (spec_decks.json pool_id); the opponent's deck is drawn uniformly from the
pool per matchup (seeded); every matchup is played from both seats.

  play       python spec_smoke.py play --spec ID --opp ID --matchups N --roster R --pool P --out F.jsonl
             [--seed0 S] [--envs E] [--shard k --shards n]
  summary    python spec_smoke.py summary F.jsonl [F2.jsonl ...]
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent


def plan(spec, opp, matchups, seed0, pool_size, own_deck):
    from towerbench.schedule import GameSpec

    rng = random.Random(f"{spec}|{opp}|{seed0}")
    out = []
    for k in range(matchups):
        od = rng.randrange(1, pool_size + 1)
        seed = seed0 + k
        for g, seats, decks in ((0, (spec, opp), (own_deck, od)), (1, (opp, spec), (od, own_deck))):
            out.append(GameSpec(run="spec-smoke", game=f"{spec}~{opp}#{k}/g{g}", matchup=f"{spec}~{opp}#{k}",
                                pair=(spec, opp), seed=seed, seats=seats, decks=decks))
    return out


def cmd_play(a):
    from towerbench import runner

    roster = json.load(open(a.roster))
    pool = json.load(open(a.pool))["decks"]
    own = json.load(open(HERE / "spec_decks.json"))["entries"][a.spec]["pool_id"]
    games = plan(a.spec, a.opp, a.matchups, a.seed0, len(pool), own)
    games = games[a.shard::a.shards]
    res = runner.play(games, roster, pool, a.install, a.tables, a.out, envs=a.envs,
                      jvm_args=["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-XX:CICompilerCount=2", "-Xmx2g"])
    print(json.dumps(res, default=str, indent=1))


def cmd_summary(a):
    rows = [json.loads(x) for f in a.files for x in open(f) if x.strip()]
    by = {}
    for r in rows:
        spec = next(s for s in r["seats"] if s.startswith("spec-"))
        opp = next(s for s in r["seats"] if s != spec) if r["seats"][0] != r["seats"][1] else spec
        seat = r["seats"].index(spec)
        k = (spec, opp, r["hardware"]["gpu"] is not None)
        b = by.setdefault(k, {"games": 0, "wins": 0, "draws": 0, "losses": 0, "none": 0, "faults": 0, "truncated": 0,
                              "illegal_spec": 0, "illegal_opp": 0, "bot_errors_spec": 0, "late_spec": 0,
                              "decisions_spec": 0, "means": [], "p95s": [], "maxes": [], "warmup": [], "stats": {},
                              "errors": [], "gpu": r["hardware"]["gpu"], "cpu": r["hardware"]["cpu"],
                              "cores": r["hardware"]["cores"]})
        b["games"] += 1
        s0 = r["score_seat0"]
        if s0 is None:
            b["none"] += 1
        else:
            s = s0 if seat == 0 else 1 - s0
            b["wins" if s == 1 else "losses" if s == 0 else "draws"] += 1
        b["faults"] += r["fault"] is not None
        b["truncated"] += bool(r["truncated"])
        b["illegal_spec"] += r["illegal"][seat]
        b["illegal_opp"] += r["illegal"][1 - seat]
        b["bot_errors_spec"] += r["bot_errors"][seat]
        b["late_spec"] += r["late"][seat]
        b["decisions_spec"] += r["decisions"][seat]
        L = r["latency_ms"][seat]
        if L["mean"] is not None:
            b["means"].append((L["mean"], r["decisions"][seat])); b["p95s"].append(L["p95"]); b["maxes"].append(L["max"])
        b["warmup"].append(r["warmup_ms"][seat])
        for m in r["error_msgs"]:
            if m[1] == seat and len(b["errors"]) < 3:
                b["errors"].append(m)
        st = r["bot_stats"][seat] or {}
        for kk, v in st.items():
            if isinstance(v, (int, float)) and not isinstance(v, bool):
                b["stats"][kk] = b["stats"].get(kk, 0) + v
            elif kk == "last_error" and v:
                b["stats"]["last_error"] = v
    out = []
    for (spec, opp, gpu), b in sorted(by.items()):
        n = sum(w for _, w in b["means"])
        mean = sum(m * w for m, w in b["means"]) / n if n else None
        out.append({"spec": spec, "opp": opp, "hardware": {"gpu": b["gpu"], "cpu": b["cpu"], "cores": b["cores"]},
                    "games": b["games"], "W-D-L": f'{b["wins"]}-{b["draws"]}-{b["losses"]}', "no_result": b["none"],
                    "faults": b["faults"], "truncated": b["truncated"], "illegal_spec": b["illegal_spec"],
                    "illegal_opp": b["illegal_opp"], "bot_errors_spec": b["bot_errors_spec"],
                    "late_spec": b["late_spec"], "decisions_spec": b["decisions_spec"],
                    "late_share": round(b["late_spec"] / max(1, b["decisions_spec"]), 4),
                    "latency_ms": {"mean": None if mean is None else round(mean, 1),
                                   "p95_worst_game": max(b["p95s"]) if b["p95s"] else None,
                                   "p95_median_game": float(np.median(b["p95s"])) if b["p95s"] else None,
                                   "max": max(b["maxes"]) if b["maxes"] else None},
                    "warmup_ms_max": max(x for x in b["warmup"] if x is not None) if any(b["warmup"]) else None,
                    "adapter_stats_sum": b["stats"], "error_examples": b["errors"]})
    print(json.dumps(out, indent=1))


def main():
    ap = argparse.ArgumentParser()
    sp = ap.add_subparsers(dest="cmd", required=True)
    p = sp.add_parser("play")
    for k in ("--spec", "--opp", "--roster", "--pool", "--out", "--install", "--tables"):
        p.add_argument(k, required=True)
    p.add_argument("--matchups", type=int, default=10)
    p.add_argument("--seed0", type=int, default=51000)
    p.add_argument("--envs", type=int, default=4)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    s = sp.add_parser("summary")
    s.add_argument("files", nargs="+")
    a = ap.parse_args()
    {"play": cmd_play, "summary": cmd_summary}[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
