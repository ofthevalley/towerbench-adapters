"""Unit rows seen in human replays (crforge rows), as the adapter names them (trained_form, tower-troop renames),
against the checkpoint vocabulary: which reach the model as <unknown> (id 1), and how often.

Usage: python -I unit_coverage.py --dataset DIR --battles N --out OUT.json
"""
import argparse, collections, json, sys
from pathlib import Path
import numpy as np
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import bc_crforge as BC  # noqa: E402

ap = argparse.ArgumentParser(); ap.add_argument("--dataset", required=True); ap.add_argument("--battles", type=int, default=300)
ap.add_argument("--out", required=True); a = ap.parse_args()
BC._import_upstream()
import torch
from live_bot.unit_facts import trained_form, TOWER_TROOP_BUILDINGS
voc = torch.load(BC.UPSTREAM / "buttercup-e8.pt", map_location="cpu", weights_only=True)["spec"]["vocabulary"]
ids = set(voc)
meta = json.loads((Path(a.dataset) / "metadata.json").read_text())
L = BC.Layout(meta["schema"], meta["vocabulary"]["names"])
E = L.e
seen, unknown, dropped, rows_total = collections.Counter(), collections.Counter(), collections.Counter(), 0
for f in sorted((Path(a.dataset) / "battles").glob("*.npz"))[:a.battles]:
    z = np.load(f)
    ent = z["entities"]
    keep = np.isin(ent[:, E["kind"]], (1, 2)) & ((ent[:, E["flags"]] & L.flag["alive"]) > 0) & (ent[:, E["row"]] >= 0)
    for r in ent[keep, E["row"]]:
        nm = L.name(int(r)); rows_total += 1
        t = trained_form(nm)
        if t is None:
            dropped[nm] += 1; continue
        if t in TOWER_TROOP_BUILDINGS:
            t = "PrincessTower"
        seen[t] += 1
        if "unit:" + t not in ids:
            unknown[t] += 1
out = {"battles": a.battles, "entity_rows": rows_total, "unit_types": len(seen),
       "unknown_types": len(unknown), "unknown_rows": sum(unknown.values()),
       "unknown": unknown.most_common(), "dropped": dropped.most_common()}
print(json.dumps({k: v for k, v in out.items()}, indent=0)[:3000])
Path(a.out).write_text(json.dumps(out, indent=1))
