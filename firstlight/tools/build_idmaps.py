"""Builds data/idmaps.json: crforge row names -> the native ids FirstLight's V4 inputs use.

Run once, locally (light: reads JSON tables, no battle):

    python -X utf8 tools/build_idmaps.py <crforge tables dir for 16.635.8> <FL-Royale root>

Everything here is static, public card data: the names crforge's observation uses for cards,
characters, projectiles, area effects and buffs, and the global ids FirstLight's native engine gives
the same rows. Global ids: characters and buildings carry theirs in crforge's tables; projectiles,
area effects and buffs take the native registry's id (FL-Royale research/route_b/global_ids_16635_8.csv)
or, for a row it does not list, FNV-1a-32 of type + name, as the native engine names them.
Card ids: table base * 1,000,000 + row index (26 characters, 27 buildings, 28 spells, 13 evolved
forms, 203 hero forms).
"""
from __future__ import annotations

import csv
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
OUT = HERE.parent / "data" / "idmaps.json"
CARD_TABLES = {26: "spells_characters", 27: "spells_buildings", 28: "spells_other", 13: "spells_evolved",
               203: "spells_hero_form"}
TOWER_ROWS = {"KingTower", "PrincessTower", "Cannoneer", "DaggerDuchess", "ChefTower", "ChefTowerKing"}


def fnv1a32(text: str) -> int:
    h = 0x811C9DC5
    for b in text.encode("utf-8"):
        h = ((h ^ b) * 0x01000193) & 0xFFFFFFFF
    return h


def rows(tables: Path, name: str) -> dict:
    return json.loads((tables / f"{name}.json").read_text(encoding="utf-8"))["rows"]


def main(tables: Path, fl_root: Path) -> None:
    props = dict(line.split("=", 1) for line in (tables / "build.properties").read_text().split("\n") if "=" in line)
    registry = {}
    with open(fl_root / "research/route_b/global_ids_16635_8.csv", encoding="utf-8") as f:
        for gid, name, typ in list(csv.reader(f))[2:]:
            registry[(typ, name)] = int(gid)

    # cards
    card, deck_card, card_cols = {}, {}, {}
    for base, table in CARD_TABLES.items():
        for name, row in rows(tables, table).items():
            cid = base * 1_000_000 + int(row["index"])
            card[name] = cid
            card_cols[name] = row.get("columns", {})
            if base in (26, 27, 28):
                deck_card[name] = cid

    # rows a unit, projectile or area effect can be shown as
    row_info = {}
    for table, typ in (("characters", "Character"), ("buildings", "Character")):
        for name, row in rows(tables, table).items():
            if name in TOWER_ROWS:
                continue
            c = row.get("columns", {})
            gid = int(row["global_id"]) & 0xFFFFFFFF if "global_id" in row else registry.get((typ, name), fnv1a32(typ + name))
            hp, shield = int(c.get("Hitpoints") or 0), int(c.get("ShieldHitpoints") or 0)
            row_info[name] = {"type": "Character", "gid": gid, "building": bool(c.get("IsBuilding")) or table == "buildings",
                              "speed": int(c.get("Speed") or 0), "deploy_ms": int(c.get("DeployTime") or 0),
                              "shield_per_hp": (shield / hp) if hp > 0 and shield > 0 else 0.0,
                              "projectile": c.get("Projectile") or None}
    for table, typ in (("projectiles", "Projectile"), ("area_effect_objects", "AreaEffect")):
        for name, row in rows(tables, table).items():
            if name in row_info:
                continue
            row_info[name] = {"type": typ, "gid": registry.get((typ, name), fnv1a32(typ + name))}

    # which card a row belongs to: the card that summons it (base cards first, then forms), a spell's
    # projectile or area effect
    row_card = {}
    for base in (26, 27, 28, 13, 203):
        for name, row in rows(tables, CARD_TABLES[base]).items():
            c = row.get("columns", {})
            for key in ("SummonCharacter", "Projectile", "AreaEffectObject"):
                target = c.get(key)
                if target and target in row_info:
                    row_card.setdefault(target, card[name])
    for name in row_info:
        if name in deck_card:
            row_card.setdefault(name, deck_card[name])

    hero_form_rows = sorted({c.get("SummonCharacter") for n, c in card_cols.items()
                             if card[n] // 1_000_000 == 203 and c.get("SummonCharacter")})
    evo_rows = sorted({c.get("SummonCharacter") for n, c in card_cols.items()
                       if card[n] // 1_000_000 == 13 and c.get("SummonCharacter")})

    buff = {}
    for name in rows(tables, "character_buffs"):
        buff[name] = registry.get(("Buff", name), fnv1a32("Buff" + name))

    # V4-side static facts: even building footprints (the native placement anchor), evolvable cards
    sys.path[:0] = [str(fl_root / "research/v16635/server16635/mobile-semantics"), str(fl_root / "research/v16635/server16635")]
    from native_runner.training.v4 import tensorizer as TZ
    from native_runner.training.v4.factory import production_semantic_bundle
    bundle = production_semantic_bundle()
    footprint, evolution, ability = {}, {}, {}
    for cid, spec in bundle.card_specs.items():
        fp = TZ.native_building_footprint(spec)
        if fp is not None:
            footprint[str(cid)] = [float(fp.width_tiles), float(fp.height_tiles)]
        evo = getattr(spec, "evolution", None)
        if evo is not None and evo.cycle_required:
            evolution[str(cid)] = [int(evo.cycle_required), evo.base_form_id, evo.evolution_form_id]
        if spec.ability_ids:
            a = bundle.ability_specs[spec.ability_ids[0]]
            ability[str(cid)] = {"ability_id": a.ability_id, "cost": a.elixir_cost, "cooldown_ms": a.cooldown_ms,
                                 "charges": a.charges, "hero": spec.kind.value == "hero"}

    out = {"data_version": props.get("data_version"), "content_sha": props.get("content_sha"),
           "card": card, "deck_card": deck_card, "row": row_info, "row_card": row_card,
           "hero_form_rows": hero_form_rows, "evo_rows": evo_rows, "buff": buff,
           "footprint": footprint, "evolution": evolution, "ability": ability}
    OUT.write_text(json.dumps(out, indent=0, sort_keys=True), encoding="utf-8")
    print(f"{OUT}: {len(card)} cards, {len(row_info)} rows ({len(row_card)} with a card), {len(buff)} buffs, "
          f"{len(footprint)} footprints, {len(evolution)} evolvable, {len(ability)} abilities")


if __name__ == "__main__":
    main(Path(sys.argv[1]), Path(sys.argv[2]))
