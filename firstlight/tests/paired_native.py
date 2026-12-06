"""Paired test: the adapter's ObservationV1 and V4 tensors against FirstLight's native ones, same battle.

FL-Royale's route B runs (research/route_b/runs/*) each hold one battle played in FirstLight's native
engine: ``dumps.json`` has the native FAIR ObservationV1 of seat 0 at ten ticks, and ``crf_doc.json``
the same battle as a crforge replay document. Here crforge labels that replay (the pinned build), the
adapter translates seat 0's observation at every decision, and at the dump ticks the two are compared:

- field by field: towers, each entity matched by (row id, owner, nearest position), the actor's
  player state, the enemy's public state, the action mask's hand slots and placement cells;
- tensor by tensor: the 89 model inputs, from a fresh tensorizer on each frame on both sides (the
  dumps are too far apart to replay the tensorizer's history).

    python -m tests.paired_native --runs <FL-Royale>/research/route_b/runs --out paired.json
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from fl_crforge import runtime as RT  # noqa: E402
from fl_crforge.harness import make_vector  # noqa: E402
from fl_crforge.translate import SeatTranslator, maps  # noqa: E402
from crforge_env import label_replays  # noqa: E402
from native_runner.contracts import EpisodeConfigV1, ObservationV1  # noqa: E402
from native_runner.training.v4.factory import build_episode_tensorizer_v4  # noqa: E402

SCHEMA_IN = None
MISSING = Counter()
KEEP = {}
EXTRA = Counter()


def tensors(obs: ObservationV1, deck_ids, forms, actor=0):
    ep = EpisodeConfigV1(ruleset_id="paired", deck0=tuple(deck_ids[0]), deck1=tuple(deck_ids[1]), seed=0,
                         tags={"deck0_form_availability": tuple(forms[0]), "deck1_form_availability": tuple(forms[1])})
    t = build_episode_tensorizer_v4(ep, actor_owner=actor)
    t.reject_unknown_public_semantics = False
    t.start_episode(obs, initial_elixir={0: 5.0, 1: 5.0})
    b = t.tensorize(obs, validate=False)
    out = {}
    for spec in SCHEMA_IN["inputs"][:89]:
        v = b
        for part in spec["name"].split("."):
            v = getattr(v, part)
        out[spec["name"]] = v.detach().cpu().numpy() if hasattr(v, "detach") else np.asarray(v)
    return out


def near(a, b, tol):
    if a is None or b is None:
        return a is None and b is None
    return abs(float(a) - float(b)) <= tol


def compare_frame(nat: dict, ours: dict, tally: dict):
    def put(field, ok):
        tally[field][0] += int(bool(ok))
        tally[field][1] += 1

    # entities: match by gid + owner + nearest position
    pool = defaultdict(list)
    for e in ours["entities"]:
        pool[(e["native_data_global_id"], e["owner"])].append(e)
    id_map = {t: t for t in range(6)}
    matched = []
    for e in nat["entities"]:
        cands = pool.get((e["native_data_global_id"], e["owner"]), [])
        if not cands:
            put("entity.present", False)
            MISSING[e["entity_kind"] + ":" + str(e["native_data_global_id"])] += 1
            continue
        best = min(cands, key=lambda o: (o["position"][0] - e["position"][0]) ** 2 + (o["position"][1] - e["position"][1]) ** 2)
        cands.remove(best)
        put("entity.present", True)
        id_map[e["entity_id"]] = best["entity_id"]
        matched.append((e, best))
    for rest in pool.values():
        for o in rest:
            EXTRA[o["entity_kind"] + ":" + str(o["native_data_global_id"])] += 1
    for e, o in matched:
        k = e["entity_kind"]
        put("entity.card_id", e["card_id"] == o["card_id"])
        put("entity.entity_kind", e["entity_kind"] == o["entity_kind"])
        put("entity.position<=60", math.dist(e["position"], o["position"]) <= 60)
        if k == "projectile":
            ps, po = e.get("projectile_state") or {}, o.get("projectile_state") or {}
            put("projectile.source_entity", id_map.get(ps.get("source_entity"), ps.get("source_entity")) == po.get("source_entity"))
            tp, to_ = ps.get("target_position"), po.get("target_position")
            put("projectile.target_position", (tp is None and to_ is None) or (tp and to_ and math.dist(tp, to_) <= 60))
            put("projectile.causal_parent", id_map.get(e["causal_group"]["parent_entity_id"]) == o["causal_group"]["parent_entity_id"])
            continue
        if e.get("hitpoints") is not None:
            put(f"{k}.hitpoints", near(e["hitpoints"], o["hitpoints"], 0.5))
            put(f"{k}.max_hitpoints", near(e["max_hitpoints"], o["max_hitpoints"], 0.5))
            put(f"{k}.shield", near(e["shield"], o["shield"], 0.5))
        ve, vo = e.get("velocity"), o.get("velocity")
        put(f"{k}.velocity", (ve is None and vo is None) or (ve is not None and vo is not None and math.dist(ve, vo) <= 3))
        put(f"{k}.age_ms", near(e["age_ms"], o["age_ms"], 60))
        put(f"{k}.visible_target", id_map.get(e["visible_target"], e["visible_target"]) == o["visible_target"])
        put(f"{k}.causal_kind", e["causal_group"]["kind"] == o["causal_group"]["kind"])
        put(f"{k}.causal_source_card", e["causal_group"]["source_card_id"] == o["causal_group"]["source_card_id"])
        ae, ao = e.get("attack_state") or {}, o.get("attack_state") or {}
        put(f"{k}.attack_phase", ae.get("phase") == ao.get("phase"))
        put(f"{k}.cooldown_ms", near(ae.get("cooldown_remaining_ms"), ao.get("cooldown_remaining_ms"), 50))
        de, do = e.get("deployment_runtime") or {}, o.get("deployment_runtime") or {}
        put(f"{k}.deploy_phase", de.get("phase") == do.get("phase"))
        put(f"{k}.deploy_remaining_ms", near(de.get("remaining_native_ms"), do.get("remaining_native_ms"), 50))
        me, mo = e.get("movement_runtime") or {}, o.get("movement_runtime") or {}
        put(f"{k}.move_phase", me.get("phase") == mo.get("phase"))
        put(f"{k}.effective_speed", near(me.get("effective_speed"), mo.get("effective_speed"), 3))
        put(f"{k}.effects", sorted(x["attributes"].get("native_buff_global_id", 0) for x in e.get("effect_states") or [])
            == sorted(x["attributes"].get("native_buff_global_id", 0) for x in o.get("effect_states") or []))
        put(f"{k}.evolution_state", (e.get("evolution_state") is None) == (o.get("evolution_state") is None))
        put(f"{k}.visibility", (e.get("visibility_state") or {}).get("phase") == (o.get("visibility_state") or {}).get("phase"))
    # towers
    for tn, to in zip(nat["towers"], ours["towers"]):
        put("tower.hitpoints", near(tn["hitpoints"], to["hitpoints"], 0.5))
        put("tower.max_hitpoints", near(tn["max_hitpoints"], to["max_hitpoints"], 0.5))
        put("tower.visible_target", id_map.get(tn["visible_target"], tn["visible_target"]) == to["visible_target"])
        put("tower.attack_phase", (tn.get("attack_state") or {}).get("phase") == (to.get("attack_state") or {}).get("phase"))
    # players
    pn, po = nat["players"][0], ours["players"][0]
    put("actor.hand(as set; slot order is the engine's)", sorted(pn["hand"]) == sorted(po["hand"]))
    for f in ("next_card", "cycle", "deck"):
        put(f"actor.{f}", pn[f] == po[f])
    put("actor.elixir", near(pn["elixir_exact"], po["elixir_exact"], 0.011))
    put("actor.revealed_cards", sorted(pn["revealed_cards"]) == sorted(po["revealed_cards"]))
    put("actor.evolution_states", [(x["card_id"], x["phase"], x["cycle_remaining"]) for x in pn["evolution_runtime_states"]]
        == [(x["card_id"], x["phase"], x["cycle_remaining"]) for x in po["evolution_runtime_states"]])
    put("actor.hand_forms", {v["visible_card_id"]: v["form_code"] for v in pn["metadata"]["hand_runtime_by_slot"].values()}
        == {v["visible_card_id"]: v["form_code"] for v in po["metadata"]["hand_runtime_by_slot"].values()})
    en, eo = nat["players"][1], ours["players"][1]
    put("enemy.revealed_cards", sorted(en["revealed_cards"]) == sorted(eo["revealed_cards"]))
    put("enemy.hidden", en["hand"] == eo["hand"] == [] and en["elixir_exact"] is None and eo["elixir_exact"] is None)
    # mask
    mn, mo = nat["action_mask"], ours["action_mask"]
    legal_n = {pn["hand"][i] for i, ok in enumerate(mn["hand_slots"]) if ok and i < len(pn["hand"])}
    legal_o = {e["card_id"] for e in mo["placement_masks"].values()}
    put("mask.legal_cards(after the start cooldown)", legal_n == legal_o or nat["tick"] < 60)
    by_card = {e["card_id"]: e for e in mo["placement_masks"].values()}
    for k, entry in mn["placement_masks"].items():
        if not mn["hand_slots"][int(k)] or entry["card_id"] not in by_card:
            continue
        a = np.array(entry["row_major"], bool)
        b = np.array(by_card[entry["card_id"]]["row_major"], bool)
        tally["mask.cells_equal(by card)"][0] += int((a == b).sum())
        tally["mask.cells_equal(by card)"][1] += a.size
        tally["mask.ours_open_native_closed"][0] += int((b & ~a).sum())
        tally["mask.ours_open_native_closed"][1] += int(b.sum())
        tally["mask.native_open_ours_closed(rule 2 closes moved tiles)"][0] += int((a & ~b).sum())
        tally["mask.native_open_ours_closed(rule 2 closes moved tiles)"][1] += int(a.sum())
    # events (counts by type in the frame)
    # native dumps list every event since the previous dump; the adapter's frame holds the last 5 ticks
    ce = Counter(x["event_type"] for x in nat["events"] if x["tick"] > nat["tick"] - 5)
    co = Counter(x["event_type"] for x in ours["events"])
    for t in set(ce) | set(co):
        tally["events:" + t][0] += min(ce[t], co[t])
        tally["events:" + t][1] += max(ce[t], co[t])


def main():
    global SCHEMA_IN
    ap = argparse.ArgumentParser()
    ap.add_argument("--runs", required=True)
    ap.add_argument("--out", default="paired.json")
    a = ap.parse_args()
    SCHEMA_IN = RT.load_json(RT.SCHEMA)
    m = maps()
    names_of = {v: k for k, v in m["deck_card"].items()}
    v = make_vector()
    voc = v.metadata["vocabulary"]
    report = {"runs": {}, "fields": {}, "tensors": {}}
    tally = defaultdict(lambda: [0, 0])
    ttally = defaultdict(lambda: [0, 0, 0.0])
    for run in sorted(Path(a.runs).iterdir()):
        doc = run / "crf_doc.json"
        if not doc.exists():
            continue
        dumps = {d["tick"]: d["obs0"] for d in json.loads((run / "dumps.json").read_text())}
        battle = json.loads(doc.read_text())["battle"]
        deck_ids = [[r["d"] for r in battle[f"deck{o}"]["sp"]] for o in (0, 1)]
        slots = [[int(r.get("el", 0)) for r in battle[f"deck{o}"]["sp"]] for o in (0, 1)]
        decks = [[names_of[c] for c in deck_ids[o]] for o in (0, 1)]
        lab = label_replays([doc], os.environ["CRF_INSTALL"], os.environ["CRF_TABLES"], decision_ticks=5)
        rep = lab.replays[0]
        rows = [i for i in range(rep.rows) if rep.seats[i] == 0]
        tr = SeatTranslator(v.schema, voc["names"], voc["buff_names"], 0, decks, slots, "paired")
        done = 0
        errs = []
        for i in rows:
            tick = int(rep.ticks[i])
            try:
                ours = tr.observe(rep.observations[i], rep.masks[i])
            except Exception as error:
                errs.append(f"{tick}: {type(error).__name__}: {error}"[:300])
                continue
            if tick not in dumps:
                continue
            nat = dumps[tick]
            compare_frame(nat, ours, tally)
            KEEP.setdefault(run.name, []).append({"tick": tick, "ours": ours})
            try:
                tn = tensors(ObservationV1.from_mapping(nat), deck_ids, slots)
                to = tensors(ObservationV1.from_mapping(ours), deck_ids, slots)
                for name in tn:
                    x, y = tn[name], to[name]
                    ttally[name][1] += 1
                    if x.shape == y.shape:
                        diff = float(np.abs(x.astype(np.float64) - y.astype(np.float64)).max()) if x.size else 0.0
                        ttally[name][0] += int(diff <= 1e-4)
                        ttally[name][2] = max(ttally[name][2], diff)
                    else:
                        ttally[name][2] = max(ttally[name][2], float("inf"))
            except Exception as error:
                errs.append(f"tensors {tick}: {type(error).__name__}: {error}"[:300])
            done += 1
        report["runs"][run.name] = {"frames_compared": done, "label_rows": len(rows), "errors": errs[:5],
                                    "n_errors": len(errs), "translator": dict(tr.stats),
                                    "label_counts": {k: v_ for k, v_ in rep.counts.items() if isinstance(v_, (int, str))}}
        print(run.name, done, len(errs), flush=True)
    report["fields"] = {k: {"equal": v_[0], "of": v_[1], "pct": round(100.0 * v_[0] / v_[1], 1) if v_[1] else None}
                        for k, v_ in sorted(tally.items()) }
    report["missing_in_ours"] = dict(MISSING.most_common(30))
    report["extra_in_ours"] = dict(EXTRA.most_common(30))
    report["tensors"] = {k: {"equal": v_[0], "of": v_[1], "max_abs_diff": v_[2]} for k, v_ in sorted(ttally.items())}
    Path(a.out).write_text(json.dumps(report, indent=1, default=str))
    Path(a.out).with_suffix(".frames.json").write_text(json.dumps(KEEP, default=str))
    v.close()


if __name__ == "__main__":
    main()
