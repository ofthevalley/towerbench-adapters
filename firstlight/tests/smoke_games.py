"""Smoke games at level 11 (20-tick play delay, 5-tick decisions) on season decks:
FirstLight General vs crforge's ScriptedBot (each side), and General vs itself.

    python -m tests.smoke_games --decks <season_decks.json> --scripted 4 --self 2 --seed 1 --out smoke.jsonl
"""
from __future__ import annotations

import argparse
import json
import random
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fl_crforge.harness import make_vector, play  # noqa: E402


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--decks", required=True)
    ap.add_argument("--scripted", type=int, default=4, help="deck pairs vs ScriptedBot (each played on both sides)")
    ap.add_argument("--self", dest="self_games", type=int, default=2)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--out", default="smoke.jsonl")
    ap.add_argument("--model", default="general", help="general, il or active_il")
    a = ap.parse_args()
    decks = json.loads(Path(a.decks).read_text())
    rng = random.Random(a.seed)
    v = make_vector(level=11)
    games = []
    for g in range(a.scripted):
        d0, d1 = rng.sample(decks, 2)
        seed = rng.randrange(1 << 30)
        games.append((seed, (d0, d1), ("fl", "scripted")))
        games.append((seed, (d1, d0), ("scripted", "fl")))
    for g in range(a.self_games):
        d0, d1 = rng.sample(decks, 2)
        games.append((rng.randrange(1 << 30), (d0, d1), ("fl", "fl")))
    for seed, (d0, d1), players in games:
        try:
            res = play(v, seed, [d0["d"], d1["d"]], [d0["f"], d1["f"]], players, model_name=a.model)
            res["model"] = a.model
            res.pop("history", None)
        except Exception as error:
            import traceback
            traceback.print_exc()
            res = {"seed": seed, "players": players, "decks": [d0["d"], d1["d"]], "error": f"{type(error).__name__}: {error}"[:500]}
        print(json.dumps(res, default=str)[:1500], flush=True)
        with open(a.out, "a", encoding="utf-8") as f:
            f.write(json.dumps(res, default=str) + "\n")
    v.close()


if __name__ == "__main__":
    main()
