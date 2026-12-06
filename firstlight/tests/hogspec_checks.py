"""Checks specific to the Hog 2.6 specialist 2 (run on the evaluation cluster):

load         the ONNX session has General's binding (SpecModel refuses otherwise), and its file hash
determinism  the same seed and opponent give the same actions twice (specialist on its deck vs ScriptedBot)
distinct     on the same frames, the specialist and General (a shadow seat fed the identical observations,
             its actions dropped) do not decide identically: the specialist's weights are the ones running
deck         the training-deck flag is set on the specialist's own deck

    python -m tests.hogspec_checks --out hogspec_checks.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from crforge_env import ScriptedBot  # noqa: E402
from fl_crforge.bot import FirstLightBot  # noqa: E402
from fl_crforge.harness import make_vector, play  # noqa: E402
from fl_hogspec import runtime as HS  # noqa: E402
from fl_hogspec.bot import HogSpecBot, register  # noqa: E402

HOG = ["Cannon", "Skeletons", "Musketeer", "Fireball", "HogRider", "IceGolemite", "IceSpirits", "Log"]
OPP = ["Giant", "Knight", "Archer", "Fireball", "Musketeer", "MiniPekka", "Zap", "Arrows"]


def slots_of(v, forms):
    return [0 if f == "normal" else int(getattr(v.schema, {"evo": "slot_evolution", "hero": "slot_hero"}[f]))
            for f in forms]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="hogspec_checks.json")
    a = ap.parse_args()
    v = make_vector()
    res = {"model_sha256": HS.model_sha256()}
    register(1)
    res["load"] = "ok (General's binding)"
    hog_slots = slots_of(v, ["evo", "evo", "hero", "normal", "normal", "normal", "normal", "normal"])
    res["hog_slots"] = hog_slots
    decks, slots = [HOG, OPP], [hog_slots, [0] * 8]

    # determinism, through fl_crforge's own harness with the specialist registered under its name
    r1 = play(v, 5, decks, slots, ("fl", "scripted"), max_steps=600, model_name=HS.NAME)
    r2 = play(v, 5, decks, slots, ("fl", "scripted"), max_steps=600, model_name=HS.NAME)
    res["determinism"] = {"same_actions": r1["history"] == r2["history"], "steps": len(r1["history"]),
                          "plays": sum(1 for h in r1["history"] if h[1]), "errors": [r1["errors"], r2["errors"]]}

    # distinct: specialist plays seat 0; General shadows seat 0 on the same frames
    seed = 7
    v.reset([seed], [decks[0]], [decks[1]], slots0=[slots[0]], slots1=[slots[1]])
    spec = HogSpecBot(v, 0, decks, slots, episode_id="chk-spec")
    shadow = FirstLightBot(v, 0, decks, slots, episode_id="chk-gen", model_name="general")
    opp = ScriptedBot().bind(v)
    rng = np.random.default_rng(seed)
    acts = np.zeros((1, 2), np.int32)
    same = diff = both_wait = 0
    steps = 0
    while not v.dones[0] and steps < 2000:
        obs, mask = v.observations[0, 0], v.masks[0, 0]
        x = spec.act(obs, mask)
        y = shadow.act(obs, mask)
        if x == 0 and y == 0:
            both_wait += 1
        elif x == y:
            same += 1
        else:
            diff += 1
        acts[0, 0] = x
        acts[0, 1] = int(opp(v.observations[0, 1], v.masks[0, 1], rng))
        v.step(acts)
        steps += 1
    info = v.info(0)
    res["distinct"] = {"decisions": steps, "both_wait": both_wait, "same_play": same, "different": diff,
                       "winner": info["winner"], "spec_stats": {k: spec.stats[k] for k in
                                                                ("plays", "abilities", "errors", "off_mask", "no_tile",
                                                                 "training_deck")}}
    res["deck"] = {"training_deck_flag": spec.stats["training_deck"]}
    Path(a.out).write_text(json.dumps(res, indent=1, default=str))
    print(json.dumps(res, indent=1, default=str))
    v.close()


if __name__ == "__main__":
    main()
