"""Everlight smoke games on given decks (e.g. the Ice Wizard hero or Mirror decks): Everlight vs crforge's
ScriptedBot, each deck pair played with Everlight on both seats. Needs FL_BUNDLE, EV_BUNDLE, CRF_INSTALL, CRF_TABLES.

    python -m tests.smoke_everlight --decks tests/icewiz_hero_decks.json --pairs 2 --seed 11 --out smoke_ev.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crforge_env import ScriptedBot  # noqa: E402
from fl_crforge.harness import make_vector  # noqa: E402
from fl_everlight.bot import EverlightBot  # noqa: E402


def play(v, seed, decks, slots, players):
    v.reset([seed], [decks[0]], [decks[1]], slots0=[slots[0]], slots1=[slots[1]])
    seats = [EverlightBot(v, s, decks, slots, episode_id=f"ev-{seed}-{s}") if players[s] == "ev" else ScriptedBot().bind(v)
             for s in (0, 1)]
    rngs = [np.random.default_rng([seed, s]) for s in (0, 1)]
    acts = np.zeros((1, 2), dtype=np.int32)
    t0, steps, exc = time.perf_counter(), 0, [0, 0]
    while not v.dones[0] and steps < 2000:
        for s in (0, 1):
            obs, mask = v.observations[0, s], v.masks[0, s]
            p = seats[s]
            if isinstance(p, EverlightBot):
                try:
                    acts[0, s] = p.act(obs, mask)
                except Exception as error:  # noqa: BLE001
                    exc[s] += 1
                    p.stats["last_error"] = f"{type(error).__name__}: {error}"[:400]
                    acts[0, s] = 0
            else:
                acts[0, s] = int(p(obs, mask, rngs[s]))
        v.step(acts)
        steps += 1
    info, fault = v.info(0), v.fault(0)
    return {"seed": seed, "players": list(players), "decks": decks, "slots": slots, "tick": info["tick"],
            "winner": info["winner"], "crowns": [info["crowns_0"], info["crowns_1"]],
            "illegal": [info["illegal_0"], info["illegal_1"]], "fault": None if fault is None else [fault.kind, fault.signature],
            "exceptions": exc, "seconds": round(time.perf_counter() - t0, 1),
            "seat_stats": [dict(p.stats, translator=dict(p.tr.stats)) if isinstance(p, EverlightBot) else None for p in seats]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", required=True)
    ap.add_argument("--pairs", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="smoke_ev.jsonl")
    a = ap.parse_args()
    decks = json.loads(Path(a.decks).read_text())
    rng = random.Random(a.seed)
    v = make_vector(level=11)
    for _ in range(a.pairs):
        d0 = rng.choice(decks)
        d1 = rng.choice(decks)
        seed = rng.randrange(1 << 30)
        for players in (("ev", "scripted"), ("scripted", "ev")):
            res = play(v, seed, [d0["d"], d1["d"]], [d0["f"], d1["f"]], players)
            print(json.dumps(res, default=str)[:1500], flush=True)
            with open(a.out, "a", encoding="utf-8") as f:
                f.write(json.dumps(res, default=str) + "\n")
    v.close()


if __name__ == "__main__":
    main()
