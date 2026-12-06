"""Plays cr-rl-public (crrl_bot) against reference bots through TowerBench's own runner (eval/towerbench/runner.py,
unmodified). The specialist plays its own deck (spec_deck.json, appended to the pool as one more deck); the
opponent draws its deck from the pool by the usage weights (fixed local generator). Each matchup is two games on
one seed, the specialist on seat 0 then seat 1, each side keeping its deck.

--own-deck pool: the cr-rl side also draws from the pool (the generalist trial).

Usage (LADDER = the ladder folder holding crforge/, eval/ and adapters/; default: the folder holding this adapters repository):
  python run_games.py --opponent crforge-scripted --matchups 10 --out out/smoke_scripted.jsonl [--deadline]
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
L = Path(os.environ.get("LADDER", HERE.parents[1]))
for p in (HERE, HERE / "tests", L / "eval/code", L / "crforge/src/python", L / "eval/private"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from towerbench import runner  # noqa: E402
from towerbench.schedule import GameSpec, load_pool  # noqa: E402

INSTALL = str(L / "crforge/src/env/build/install/env")
TABLES = str(L / "crforge/cache/tables/16.635.8")
POOL = L / "eval/code/pool/decks.json"
WEIGHTS = L / "eval/code/pool/deck_weights.json"


def opponents():
    roster = json.loads((L / "eval/private/roster_run4.json").read_text())
    by = {b["id"]: b for b in roster["bots"]}
    out = {k: dict(by[k]) for k in ("crforge-scripted", "lily-il-20261130") if k in by}
    if "lily-il-20261130" in out:
        out["lily-il-20261130"]["args"] = dict(out["lily-il-20261130"]["args"], device="cpu")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--opponent", default="crforge-scripted")
    ap.add_argument("--matchups", type=int, default=10)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--envs", type=int, default=1)
    ap.add_argument("--own-deck", default="spec", choices=("spec", "pool"))
    ap.add_argument("--deadline", action="store_true")
    ap.add_argument("--device", default=None)
    ap.add_argument("--threads", type=int, default=1)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    pool = load_pool(POOL)
    spec = json.loads((HERE / "spec_deck.json").read_text())
    spec_id = len(pool) + 1
    pool = pool + [dict(spec, id=spec_id)]
    w = json.loads(WEIGHTS.read_text())
    weights = np.asarray(w["weights"] if isinstance(w, dict) else w, float)
    weights = weights / weights.sum()
    me = "spec-crrl-graveyard" if a.own_deck == "spec" else "crrl-ppo724m"
    audit = os.environ.get("CRRL_BOT") == "audit" or "audit" in Path(a.out).name   # audit bot (tests/checks.py)
    fac = "checks:make_audit" if audit else "crrl_bot:make"
    bot = {"id": me, "factory": fac, "args": {"tables": TABLES, "device": a.device, "threads": a.threads}}
    opp = opponents()[a.opponent]
    roster = {"bots": [bot, opp]}
    rng = np.random.default_rng(a.seed)
    games = []
    for k in range(a.matchups):
        s = int(rng.integers(-2**31, 2**31 - 1))
        d_opp = int(rng.choice(len(weights), p=weights)) + 1
        d_me = spec_id if a.own_deck == "spec" else int(rng.choice(len(weights), p=weights)) + 1
        m = f"{me}~{a.opponent}#{k}"
        games.append(GameSpec("crrl", m + "/g0", m, (me, a.opponent), s, (me, a.opponent), (d_me, d_opp)))
        games.append(GameSpec("crrl", m + "/g1", m, (me, a.opponent), s, (a.opponent, me), (d_opp, d_me)))
    jvm = ["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-XX:CICompilerCount=2", "-Xmx1g"]
    out = runner.play(games, roster, pool, INSTALL, TABLES, a.out, envs=a.envs, jvm_args=jvm,
                      deadline_ms=runner.R.DECISION_DEADLINE_MS if a.deadline else None)
    print(json.dumps({k: v for k, v in out.items()}, default=str))


if __name__ == "__main__":
    main()
