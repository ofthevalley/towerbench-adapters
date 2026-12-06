"""Checks on live crforge battles (run on the evaluation cluster):

actions      a V4 play converted to crforge lands where V4 meant it: a troop at its cell centre, an
             even-footprint building (Tesla) at its cell corner (V4's subcell offset), both seats
hidden       the adapter's inputs do not move with the enemy's hidden state: a battle where the enemy
             gives a play and one where it waits give the same ObservationV1 and tensors until the play
             runs; a Royal Ghost and a cloaked unit stay listed; an enemy champion's ability shows as a
             public activation
determinism  the same seed and the same opponent give the same actions twice

    python -m tests.live_checks --out live.json
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fl_crforge.harness import make_vector, play  # noqa: E402
from fl_crforge.translate import SeatTranslator, ENTITY_BASE  # noqa: E402
from fl_crforge import translate as T  # noqa: E402

TESLA_DECK = ["Tesla", "Knight", "Archer", "Fireball", "Ghost", "Giant", "Zap", "Musketeer"]
QUEEN_DECK = ["ArcherQueen", "Knight", "Archer", "Musketeer", "Giant", "MiniPekka", "Fireball", "Arrows"]


def translators(v, decks, slots):
    voc = v.metadata["vocabulary"]
    return [SeatTranslator(v.schema, voc["names"], voc["buff_names"], s, decks, slots, f"live-{s}") for s in (0, 1)]


def step(v, a0=0, a1=0):
    v.step(np.array([[a0, a1]], dtype=np.int32))


def check_actions(v):
    """Plays each card once per seat at an open tile; compares the spawn with V4's intended point."""
    out = []
    decks, slots = [TESLA_DECK, TESLA_DECK], [[0] * 8, [0] * 8]
    for seat in (0, 1):
        for card in ("Tesla", "Knight", "Giant"):
            for trial in range(3):
                v.reset([100 + trial], [decks[0]], [decks[1]], slots0=[slots[0]], slots1=[slots[1]])
                trs = translators(v, decks, slots)
                rng = np.random.default_rng([seat, trial])
                done = False
                for _ in range(700):
                    obs, mask = v.observations[0, seat], v.masks[0, seat]
                    for s in (0, 1):
                        d = trs[s].observe(v.observations[0, s], v.masks[0, s])
                        if s == seat:
                            mine = d
                    hand = mine["players"][seat]["hand"]
                    cid = trs[seat].m["deck_card"][card]
                    if not done and cid in hand:
                        slot = mine["players"][seat]["metadata"]["hand_slot_by_card"][str(cid)]
                        entry = mine["action_mask"]["placement_masks"].get(str(slot))
                        if entry is not None:
                            cells = np.argwhere(np.array(entry["row_major"]))
                            gy, gx = (int(c) for c in cells[rng.integers(len(cells))])
                            even = entry.get("footprint_width_tiles") is not None and int(entry["footprint_width_tiles"]) % 2 == 0
                            action = trs[seat].action_of(slot, gx, gy, even)
                            col_row = v.schema.decode(action)[1:] if action else None
                            before = {e["entity_id"] for e in mine["entities"]}
                            acts = [0, 0]
                            acts[seat] = action or 0
                            step(v, *acts)
                            rows = []
                            for _ in range(12):   # the play runs 20 ticks later; take the unit at first sight
                                d = trs[seat].observe(v.observations[0, seat], v.masks[0, seat])
                                rows = [e for e in d["entities"] if e["entity_id"] not in before and e["owner"] == seat
                                        and e["card_id"] == cid]
                                if rows:
                                    break
                                step(v)
                            want = (gx + (1.0 if even else 0.5)) * 1000, (gy + (1.0 if even else 0.5)) * 1000
                            got = rows[0]["position"] if rows else None
                            out.append({"seat": seat, "card": card, "cell": [gx, gy], "even": even, "tile": col_row,
                                        "open_in_crforge": bool(action and v.masks is not None),
                                        "want": want, "got": got,
                                        "error_units": None if got is None else float(np.hypot(got[0] - want[0], got[1] - want[1]))})
                            done = True
                            break
                    step(v)
                if not done:
                    out.append({"seat": seat, "card": card, "trial": trial, "not_played": True})
    ok = [r for r in out if r.get("error_units") is not None]
    return {"plays": out, "landed": len(ok), "exact(<=1 unit)": sum(r["error_units"] <= 1 for r in ok),
            "max_error_units": max((r["error_units"] for r in ok), default=None)}


def check_hidden(v, tensorize):
    """Seat 0's adapter output with seat 1 giving a play vs waiting, until the play runs."""
    decks, slots = [TESLA_DECK, TESLA_DECK], [[0] * 8, [0] * 8]
    res = {}
    runs = []
    for enemy_plays in (False, True):
        v.reset([7], [decks[0]], [decks[1]], slots0=[slots[0]], slots1=[slots[1]])
        tr = translators(v, decks, slots)[0]
        frames = []
        given_at = None
        for k in range(80):
            d = tr.observe(v.observations[0, 0], v.masks[0, 0])
            frames.append(d)
            a1 = 0
            tick = d["tick"]
            if enemy_plays and given_at is None and tick >= 120:
                open_ = np.flatnonzero(v.masks[0, 1][1:v.schema.first_ability]) + 1
                if len(open_):
                    a1 = int(open_[len(open_) // 2])
                    given_at = tick
            step(v, 0, a1)
        runs.append((frames, given_at))
    (fa, _), (fb, given) = runs
    same = []
    for x, y in zip(fa, fb):
        if given is not None and x["tick"] > given + 15:
            break
        jx, jy = json.dumps(x, sort_keys=True, default=str), json.dumps(y, sort_keys=True, default=str)
        same.append(jx.replace('"live-0"', "") == jy.replace('"live-0"', ""))
    res["enemy_play_given_at"] = given
    res["frames_compared_before_run"] = len(same)
    res["identical_observations"] = all(same)
    # tensors on the last compared frame
    tx, ty = tensorize(fa[len(same) - 1]), tensorize(fb[len(same) - 1])
    res["identical_tensors_last_frame"] = all(np.array_equal(tx[k], ty[k]) for k in tx)
    # first frame after the run differs (the play is seen)
    later = [x["tick"] for x, y in zip(fa, fb) if json.dumps(x, sort_keys=True, default=str) != json.dumps(y, sort_keys=True, default=str)]
    res["first_differing_tick"] = later[0] if later else None

    # a Royal Ghost and an enemy champion's ability
    decks, slots = [TESLA_DECK, QUEEN_DECK], [[0] * 8, [0] * 8]
    v.reset([11], [decks[0]], [decks[1]], slots0=[slots[0]], slots1=[slots[1]])
    trs = translators(v, decks, slots)
    dbg = {"in_hand": 0, "legal": 0, "queen_id": trs[1].m["deck_card"]["ArcherQueen"]}
    ghost_seen, ghost_hidden, ghost_played, ability_events, ability_used, queen_rows, queen_played = 0, 0, False, 0, False, 0, False
    for k in range(1100):
        ds = [trs[s].observe(v.observations[0, s], v.masks[0, s]) for s in (0, 1)]
        a0 = a1 = 0
        # seat 0 plays the Ghost once
        if not ghost_played:
            cid = trs[0].m["deck_card"]["Ghost"]
            hm = ds[0]["players"][0]["metadata"]["hand_slot_by_card"]
            if str(cid) in hm and ds[0]["action_mask"]["hand_slots"][hm[str(cid)]]:
                slot = hm[str(cid)]
                a0 = v.schema.play(slot, 9, 10)
                if not v.masks[0, 0][a0]:
                    open_ = np.flatnonzero(v.masks[0, 0][1 + slot * 576:1 + (slot + 1) * 576])
                    a0 = 1 + slot * 576 + int(open_[0]) if len(open_) else 0
                ghost_played = a0 != 0
        else:
            g = [e for e in ds[1]["entities"] if e["owner"] == 0 and e["card_id"] == trs[1].m["deck_card"]["Ghost"]]
            ghost_seen += bool(g)
            ghost_hidden += any((e.get("visibility_state") or {}).get("phase") == "hidden" for e in g)
        # seat 1 plays the Archer Queen, then taps her ability when open
        if not ability_used:
            ab = v.masks[0, 1][v.schema.first_ability:]
            if ab.any():
                a1 = v.schema.first_ability + int(np.flatnonzero(ab)[0])
                ability_used = True
            else:
                cid = trs[1].m["deck_card"]["ArcherQueen"]
                hm = ds[1]["players"][1]["metadata"]["hand_slot_by_card"]
                dbg["in_hand"] += str(cid) in hm
                dbg["legal"] += str(cid) in hm and ds[1]["action_mask"]["hand_slots"][hm[str(cid)]]
                dbg["hand_sample"] = ds[1]["players"][1]["hand"]
                if str(cid) in hm and ds[1]["action_mask"]["hand_slots"][hm[str(cid)]] and not any(
                        e["card_id"] == cid and e["owner"] == 1 for e in ds[1]["entities"]):
                    slot = hm[str(cid)]
                    open_ = np.flatnonzero(v.masks[0, 1][1 + slot * 576:1 + (slot + 1) * 576])
                    a1 = 1 + slot * 576 + int(open_[len(open_) // 2]) if len(open_) else 0
        ability_events += sum(e["event_type"] == "ability_activation" and e["owner"] == 1 for e in ds[0]["events"])
        qid = trs[0].m["deck_card"]["ArcherQueen"]
        queen_rows += any(e["owner"] == 1 and e["card_id"] == qid for e in ds[0]["entities"])
        queen_played = queen_played or a1 not in (0,) and a1 < v.schema.first_ability
        step(v, a0, a1)
        if v.dones[0]:
            break
    res["ghost"] = {"played": ghost_played, "frames_listed_to_enemy": ghost_seen, "frames_hidden_flag": ghost_hidden}
    res["enemy_champion"] = {"queen_play_given": queen_played, "ability_tapped": ability_used, "activation_events_seen_by_seat0": ability_events,
                             "frames_queen_listed": queen_rows, "debug": dbg,
                             "translator_seat0": dict(trs[0].stats)}
    return res


def check_determinism(v):
    decks, slots = [TESLA_DECK, QUEEN_DECK], [[0] * 8, [0] * 8]
    a = play(v, 5, decks, slots, ("fl", "scripted"), max_steps=500)
    b = play(v, 5, decks, slots, ("fl", "scripted"), max_steps=500)
    return {"same_actions": a["history"] == b["history"], "steps": len(a["history"]),
            "plays": sum(1 for h in a["history"] if h[1]), "errors": [a["errors"], b["errors"]]}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="live.json")
    ap.add_argument("--only", default="actions,hidden,determinism")
    args = ap.parse_args()
    from fl_crforge import runtime as RT
    from fl_crforge.translate import maps
    from native_runner.contracts import EpisodeConfigV1, ObservationV1
    from native_runner.training.v4.factory import build_episode_tensorizer_v4
    schema_in = RT.load_json(RT.SCHEMA)

    def tensorize(d):
        m = maps()
        ids = [tuple(m["deck_card"][n] for n in TESLA_DECK)] * 2
        ep = EpisodeConfigV1(ruleset_id="live", deck0=ids[0], deck1=ids[1], seed=0,
                             tags={"deck0_form_availability": (0,) * 8, "deck1_form_availability": (0,) * 8})
        t = build_episode_tensorizer_v4(ep, actor_owner=0)
        t.reject_unknown_public_semantics = False
        o = ObservationV1.from_mapping(d)
        t.start_episode(o, initial_elixir={0: 5.0, 1: 5.0})
        b = t.tensorize(o, validate=False)
        out = {}
        for spec in schema_in["inputs"][:89]:
            x = b
            for part in spec["name"].split("."):
                x = getattr(x, part)
            out[spec["name"]] = x.detach().cpu().numpy()
        return out

    v = make_vector()
    res = {"even_corner_frame": T.EVEN_CORNER_FRAME}
    for name in args.only.split(","):
        try:
            res[name] = {"actions": lambda: check_actions(v), "hidden": lambda: check_hidden(v, tensorize),
                         "determinism": lambda: check_determinism(v)}[name]()
        except Exception as error:
            import traceback
            traceback.print_exc()
            res[name] = {"error": f"{type(error).__name__}: {error}"[:500]}
        print(name, json.dumps(res[name], default=str)[:600], flush=True)
    Path(args.out).write_text(json.dumps(res, indent=1, default=str))
    v.close()


if __name__ == "__main__":
    main()
