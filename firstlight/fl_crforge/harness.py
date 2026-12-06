"""Plays crforge battles with FirstLightBot seats (and crforge's ScriptedBot), one battle per vector."""
from __future__ import annotations

import os
import time
import traceback

import numpy as np

from crforge_env import LadderConfig, ScriptedBot, VectorBattle

from .bot import FirstLightBot

JVM_ARGS = ["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-XX:CICompilerCount=2", "-Xms256m", "-Xmx1g"]


def make_vector(install=None, tables=None, level=11):
    cfg = LadderConfig(decision_ticks=5, level=level, tower_level=level, mask_version=2, arena="Arena1")
    v = VectorBattle(1, 1, install=install or os.environ["CRF_INSTALL"], tables=tables or os.environ["CRF_TABLES"],
                     config=cfg, jvm_args=JVM_ARGS)
    v.set_autoreset(False)
    return v


def play(v, seed, decks, slots, players, threads=1, on_step=None, max_steps=2000, model_name=None):
    """players: per seat "fl" or "scripted". decks/slots per side (names, flags). Returns a result dict."""
    v.reset([seed], [decks[0]], [decks[1]], slots0=[slots[0]], slots1=[slots[1]])
    seats = []
    for seat in (0, 1):
        if players[seat] == "fl":
            seats.append(FirstLightBot(v, seat, decks, slots, episode_id=f"crf-{seed}-{seat}", threads=threads,
                                       model_name=model_name))
        else:
            seats.append(ScriptedBot().bind(v))
    rngs = [np.random.default_rng([seed, s]) for s in (0, 1)]
    t0 = time.perf_counter()
    acts = np.zeros((1, 2), dtype=np.int32)
    history = []
    steps = 0
    errors = [0, 0]
    while not v.dones[0] and steps < max_steps:
        for seat in (0, 1):
            obs, mask = v.observations[0, seat], v.masks[0, seat]
            p = seats[seat]
            if isinstance(p, FirstLightBot):
                try:
                    a = p.act(obs, mask)
                except Exception as error:  # keep the game going; reported
                    errors[seat] += 1
                    p.stats["errors"] += 1
                    p.stats["last_error"] = f"{type(error).__name__}: {error}"[:400]
                    if p.stats["errors"] <= 2:
                        traceback.print_exc()
                    a = 0
            else:
                a = int(p(obs, mask, rngs[seat]))
            acts[0, seat] = a
        history.append((int(v.infos[0, v.schema.info["tick"]]), int(acts[0, 0]), int(acts[0, 1])))
        if on_step is not None:
            on_step(v, seats, acts)
        v.step(acts)
        steps += 1
    info = v.info(0)
    fault = v.fault(0)
    out = {"seed": seed, "players": list(players), "decks": [list(d) for d in decks], "slots": [list(s) for s in slots],
           "tick": info["tick"], "winner": info["winner"], "crowns": [info["crowns_0"], info["crowns_1"]],
           "truncated": info["truncated"], "illegal": [info["illegal_0"], info["illegal_1"]],
           "not_modelled": info["not_modelled"], "fault": None if fault is None else [fault.kind, fault.signature],
           "seconds": round(time.perf_counter() - t0, 1), "errors": errors, "seat_stats": [], "history": history}
    for seat in (0, 1):
        p = seats[seat]
        if isinstance(p, FirstLightBot):
            st = dict(p.stats)
            st["translator"] = dict(p.tr.stats)
            out["seat_stats"].append(st)
        else:
            out["seat_stats"].append(None)
    for seat in (0, 1):
        si = v.seat_info(0, seat)
        out.setdefault("seat_info", []).append({k: si[k] for k in si if isinstance(si[k], (int, float, str))})
    return out
