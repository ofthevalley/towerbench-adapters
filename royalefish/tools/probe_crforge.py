"""Probe: what crforge's field export holds for champions, heroes, evolutions, plays and spells.

Plays one scripted battle per deck pair on 1-tick decisions and dumps both seats' views (plus a few
hidden fields, for calibration only: this tool is not the adapter) every 5 ticks as JSON lines.
Usage: python -I probe_crforge.py --install ... --tables ... --out probe_crf.jsonl
"""
import argparse, json, sys
import numpy as np
from crforge_env import LadderConfig, VectorBattle
from crforge_env.fields import Registry

EVO, HERO = 1, 2
PAIRS = [
    ((["ArcherQueen", "Knight", "Archer", "Musketeer", "Giant", "Fireball", "Arrows", "Ghost"], [0, EVO, 0, HERO, 0, 0, 0, 0]),
     (["GoldenKnight", "Miner", "Knight", "Musketeer", "IceWizard", "Log", "Zap", "Poison"], [0, 0, EVO, 0, HERO, 0, 0, 0])),
    ((["Monk", "SkeletonArmy", "Witch", "Rocket", "Tombstone", "GoblinBarrel", "Tornado", "Valkyrie"], [0, EVO, 0, 0, 0, 0, 0, HERO]),
     (["MightyMiner", "Graveyard", "Freeze", "Bats", "IceSpirits", "Mirror", "Wizard", "Earthquake"], [0, 0, 0, EVO, EVO, 0, HERO, 0])),
]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--install", required=True); ap.add_argument("--tables", required=True); ap.add_argument("--out", required=True)
    ap.add_argument("--ticks", type=int, default=2400)
    a = ap.parse_args()
    v = VectorBattle(1, 1, install=a.install, tables=a.tables, fields=True,
                     config=LadderConfig(decision_ticks=1, level=11, tower_level=11, mask_version=2, arena="Arena1"),
                     jvm_args=["-XX:ActiveProcessorCount=1", "-XX:+UseSerialGC", "-Xmx1g"])
    reg = Registry.from_metadata(v.metadata["fields"])
    F = reg.views(v.fields)
    names = v.vocabulary
    out = open(a.out, "w")
    out.write(json.dumps({"meta": {"vocabulary": names, "buff_names": v.buff_names, "schema": v.metadata["schema"]["version"],
                                   "registry": v.metadata["fields"]["version"], "data_version": v.data_version,
                                   "scales": v.metadata.get("scales"), "first_ability": v.schema.first_ability}}) + "\n")
    v.set_autoreset(False)
    s = v.schema
    for p, (d0, d1) in enumerate(PAIRS):
        v.reset([1000 + p], [d0[0]], [d1[0]], slots0=[d0[1]], slots1=[d1[1]])
        rng = np.random.default_rng(p)
        t = 0
        while not v.dones[0] and t < a.ticks:
            t = int(v.infos[0, s.info["tick"]])
            acts = np.zeros((1, 2), np.int32)
            if t % 20 == 0:
                for seat in (0, 1):
                    m = v.masks[0, seat]
                    ab = np.flatnonzero(m[s.first_ability:]) + s.first_ability
                    if len(ab) and rng.random() < 0.7:
                        acts[0, seat] = int(ab[0]); continue
                    op = np.flatnonzero(m[1:s.first_ability]) + 1
                    if len(op) and rng.random() < 0.6:
                        acts[0, seat] = int(op[rng.integers(len(op))])
            if t % 5 == 0 or acts.any():
                rec = {"pair": p, "tick": t, "acts": acts[0].tolist()}
                for name in ("game.tick", "game.time_ms", "game.overtime", "game.full_bar_ms", "game.play_open_in_ticks", "game.section_left_ms"):
                    rec[name] = int(F[name][0])
                for seat in (0, 1):
                    sv = {}
                    for name, f in reg.fields.items():
                        if f.alias_of or f.size == 0:
                            continue
                        if f.tag == "seat" and not name.startswith("entity."):
                            sv[name] = F[name][0, seat].tolist()
                    vis = np.flatnonzero(F["entity.visible"][0, seat])
                    rows = []
                    for k in vis:
                        r = {n.split(".", 1)[1]: F[n][0, seat, k].tolist() for n in reg.fields if n.startswith("entity.") and reg.field(n).tag == "seat"
                             and reg.field(n).size and len(reg.field(n).shape) >= 2 and n not in ("entity.visible",)}
                        r["row_name"] = names[r["row"]] if r["row"] >= 0 else None
                        r["k"] = int(k)
                        rows.append(r)
                    sv["rows"] = rows
                    for name in ("enemy.ability.state.true", "enemy.ability.champion.true", "enemy.ability.cooldown_ms.true", "enemy.ability.charges.true"):
                        sv[name] = F[name][0, seat].tolist()
                    rec[f"seat{seat}"] = sv
                rec["true_rows"] = [{"k": int(k), "row": names[int(F["entity.row.true"][0, k])] if F["entity.row.true"][0, k] >= 0 else None,
                                     "side": int(F["entity.side.true"][0, k]), "x": int(F["entity.x.true"][0, k]), "y": int(F["entity.y.true"][0, k]),
                                     "kind": int(F["entity.kind.true"][0, k])}
                                    for k in np.flatnonzero(F["entity.present"][0])]
                out.write(json.dumps(rec) + "\n")
            v.step(acts)
        info = v.info(0)
        out.write(json.dumps({"pair": p, "end": info, "fault": None if v.fault(0) is None else str(v.fault(0))}) + "\n")
        print("pair", p, info, flush=True)
    out.close(); v.close()


if __name__ == "__main__":
    sys.exit(main())
