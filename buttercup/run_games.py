"""Plays Buttercup against reference bots through TowerBench's own runner (eval/towerbench/runner.py, unmodified).

Every candidate decision interval plays the same matchups: the same battle seeds and the same deck pair (drawn from
the pool by its usage weights with a fixed local generator), each matchup twice with the seats swapped, as the ladder
schedules them. Decisions are timed but not forfeited (``--deadline`` to enforce 250 ms).

Usage (python -I, paths set here):
  python -I run_games.py --interval 10 --opponent crforge-scripted --matchups 6 --out out/games_i10_scripted.jsonl
"""
from __future__ import annotations

import argparse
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
ROOT = Path(os.environ.get("TOWERBENCH_ROOT", HERE.parents[2]))
for p in (HERE, ROOT / "RoyaleLadder/eval", ROOT / "crforge_eval/crforge/python", ROOT / "crforge_eval/clash-ai"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from towerbench import runner  # noqa: E402
from towerbench.schedule import GameSpec, load_pool  # noqa: E402

INSTALL = os.environ.get("CRF_INSTALL") or str(ROOT / "crforge_eval/crforge/env/build/install/env")
TABLES = os.environ.get("CRF_TABLES") or str(ROOT / "crforge_eval/cache/tables/16.635.8")
POOL = ROOT / "RoyaleLadder/eval/pool/decks.json"
WEIGHTS = ROOT / "RoyaleLadder/eval/pool/deck_weights.json"
OPPONENTS = {
    "crforge-scripted": {"id": "crforge-scripted", "factory": "towerbench.bots.scripted:make"},
    "lily-il-20261130": {"id": "lily-il-20261130", "factory": "towerbench.bots.clashai_net:make",
                         "args": {"checkpoint": str(ROOT / "crforge_eval/clash-ai/checkpoints/lily-il-20261130.pt"),
                                  "sha256": "fc31a2a8b96a1e83705ecee582e2a8eafe1632ffb19aa093ec8bb57689179398",
                                  "device": "cpu"}},
}


def schedule(bc_id: str, opp: str, matchups: int, seed: int, pool: list[dict]) -> list[GameSpec]:
    w = json.loads(WEIGHTS.read_text())
    weights = np.asarray(w["weights"] if isinstance(w, dict) else w, float)
    rng = np.random.default_rng(seed)
    games = []
    for k in range(matchups):
        s = int(rng.integers(-2**31, 2**31 - 1))
        d = rng.choice(len(pool), size=2, p=weights / weights.sum()) + 1
        m = f"bc~{opp}#{k}"
        games.append(GameSpec("bcdev", m + "/g0", m, (bc_id, opp), s, (bc_id, opp), (int(d[0]), int(d[1]))))
        games.append(GameSpec("bcdev", m + "/g1", m, (bc_id, opp), s, (opp, bc_id), (int(d[0]), int(d[1]))))
    return games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--interval", type=int, default=10)
    ap.add_argument("--opponent", default="crforge-scripted", help="a reference bot (" + ", ".join(OPPONENTS) + "), 'self', or bc-iN (Buttercup at interval N)")
    ap.add_argument("--matchups", type=int, default=6)
    ap.add_argument("--seed", type=int, default=20261205)
    ap.add_argument("--envs", type=int, default=2)
    ap.add_argument("--frame", default=None)
    ap.add_argument("--no-aliases", action="store_true")
    ap.add_argument("--deadline", action="store_true")
    ap.add_argument("--threads", type=int, default=1, help="torch threads for Buttercup")
    ap.add_argument("--cores", type=int, default=0, help="pin this process to N physical cores (logical processors 0, 2, 4, ...: one hyperthread "
                                                         "of each; Windows)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.cores:
        import ctypes
        k32 = ctypes.windll.kernel32
        k32.GetCurrentProcess.restype = ctypes.c_void_p
        if not k32.SetProcessAffinityMask(ctypes.c_void_p(k32.GetCurrentProcess()), ctypes.c_size_t(sum(1 << (2 * i) for i in range(a.cores)))):
            raise OSError("SetProcessAffinityMask failed")
    pool = load_pool(POOL)
    bc_id = f"buttercup-i{a.interval}" + ("-noalias" if a.no_aliases else "")
    bc = {"id": bc_id, "factory": "bc_bot:make",
          "args": {"interval_ticks": a.interval, "frame": a.frame, "aliases": not a.no_aliases,
                   "threads": a.threads}}
    if a.opponent.startswith("bc-i"):
        other = {"id": f"buttercup-{a.opponent[3:]}-opp", "factory": "bc_bot:make",
                 "args": {"interval_ticks": int(a.opponent[4:]), "frame": a.frame, "aliases": not a.no_aliases,
                          "threads": a.threads}}
        roster = {"bots": [bc, other]}
        games = schedule(bc_id, other["id"], a.matchups, a.seed, pool)
    elif a.opponent == "self":
        other = dict(bc, id=bc_id + "-b")
        roster = {"bots": [bc, other]}
        games = schedule(bc_id, other["id"], a.matchups, a.seed, pool)
    else:
        roster = {"bots": [bc, OPPONENTS[a.opponent]]}
        games = schedule(bc_id, a.opponent, a.matchups, a.seed, pool)
    jvm = ["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-XX:CICompilerCount=2", "-Xmx1g"]
    out = runner.play(games, roster, pool, INSTALL, TABLES, a.out, envs=a.envs, jvm_args=jvm,
                      deadline_ms=runner.R.DECISION_DEADLINE_MS if a.deadline else None)
    print(json.dumps({k: v for k, v in out.items() if k != "hardware"}, default=str))


if __name__ == "__main__":
    main()
