"""Migrate FirstLight's Hog 2.6 specialist 2 (main branch, 15.535.86 catalogs) to the 16.635 catalogs, exactly as
FL-Royale migrated General (research/v16635/tools/migrate_checkpoint.py: stock key dump, then --old-keys under
forms16 + fl16 with the ws16 workspace). Weights unchanged; only catalog-indexed rows are remapped by key.

Every checkpoint load here is torch.load(weights_only=True) (forced process-wide, see _safe_torch), after a
pickletools inspection of the archive's pickle (`inspect`). Run on a CPU node.

  inspect  --ckpt X --out X.inspect.json                 (any cwd)
  keys     --ckpt X --out X.keys.json                     (cwd = FirstLight_CR root: stock 15.535.86 model)
  migrate  --ckpt X --keys X.keys.json --workspace WS16 --flr FLR --out NEW.pt   (cwd = FirstLight_CR root)
  compare  --a A.pt --b B.pt                              (bitwise state-dict / contract comparison)
  keyscmp  --a A.keys.json --b B.keys.json                (row keys identical?)
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import pickletools
import sys
import zipfile
from pathlib import Path

# Globals a plain tensor checkpoint may reference; anything else is reported and refused.
ALLOWED_GLOBALS = {
    ("collections", "OrderedDict"),
    ("torch._utils", "_rebuild_tensor_v2"),
    ("torch._utils", "_rebuild_parameter"),
    ("torch", "FloatStorage"), ("torch", "LongStorage"), ("torch", "IntStorage"), ("torch", "BoolStorage"),
    ("torch", "ByteStorage"), ("torch", "DoubleStorage"), ("torch", "HalfStorage"), ("torch", "BFloat16Storage"),
    ("torch", "ShortStorage"), ("torch", "CharStorage"),
    ("torch", "float32"), ("torch", "int64"), ("torch", "uint8"), ("torch", "bool"),
}


def sha(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for part in iter(lambda: f.read(1 << 20), b""):
            h.update(part)
    return h.hexdigest()


def _safe_torch():
    import torch
    original = torch.load
    if getattr(original, "_hogspec_safe", False):
        return torch

    def load(*a, **k):
        k["weights_only"] = True
        return original(*a, **k)

    load._hogspec_safe = True
    torch.load = load
    return torch


def pickle_globals(path) -> dict:
    """Every GLOBAL / STACK_GLOBAL the archive's pickle names, without unpickling anything."""
    found, other_ops = {}, set()
    with zipfile.ZipFile(path) as z:
        pkls = [n for n in z.namelist() if n.endswith(".pkl")]
        for name in pkls:
            data = z.read(name)
            strings = []
            for op, arg, _pos in pickletools.genops(io.BytesIO(data)):
                if op.name in ("SHORT_BINUNICODE", "BINUNICODE", "UNICODE", "BINUNICODE8"):
                    strings.append(arg)
                if op.name == "GLOBAL":
                    mod, _, nm = arg.partition(" ")
                    found[(mod, nm)] = found.get((mod, nm), 0) + 1
                elif op.name == "STACK_GLOBAL":
                    key = (strings[-2], strings[-1])
                    found[key] = found.get(key, 0) + 1
                elif op.name in ("REDUCE", "BUILD", "INST", "OBJ", "NEWOBJ", "NEWOBJ_EX"):
                    other_ops.add(op.name)
    return {"pickles": pkls, "globals": {f"{m}.{n}": c for (m, n), c in sorted(found.items())},
            "disallowed": sorted(f"{m}.{n}" for (m, n) in found if (m, n) not in ALLOWED_GLOBALS),
            "object_ops": sorted(other_ops)}


def cmd_inspect(a):
    g = pickle_globals(a.ckpt)
    out = {"file": str(a.ckpt), "sha256": sha(a.ckpt), "bytes": os.path.getsize(a.ckpt), "pickle": g}
    if g["disallowed"]:
        out["weights_only_load"] = "skipped: disallowed globals"
    else:
        torch = _safe_torch()
        p = torch.load(a.ckpt, map_location="cpu")
        sd = p.get("model_state_dict", {})
        out.update({
            "weights_only_load": "ok", "top_keys": sorted(p),
            "schema": p.get("schema"), "checkpoint_id": p.get("checkpoint_id"),
            "update_step": p.get("update_step"), "training_stage": p.get("training_stage"),
            "temperatures": {k: p.get(k) for k in ("ppo_gate_temperature", "ppo_action_temperature",
                                                   "ppo_continue_temperature")},
            "params": int(sum(v.numel() for v in sd.values())), "tensors": len(sd),
            "catalog_ids": (p.get("contract") or {}).get("catalog_ids"),
            "extra": json.loads(json.dumps(p.get("extra"), default=lambda o: f"<{type(o).__name__}>"))
            if p.get("extra") is not None else None,
        })
    Path(a.out).write_text(json.dumps(out, indent=1, default=str), encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k != "extra"}, indent=1, default=str)[:4000])


def _migrate_module(flr: Path):
    import importlib.util
    spec = importlib.util.spec_from_file_location("fl_migrate_checkpoint",
                                                  flr / "research/v16635/tools/migrate_checkpoint.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cmd_keys(a):
    """FL-Royale's stock step (migrate_checkpoint.py --dump-keys), with a weights-only load."""
    torch = _safe_torch()
    sys.path.insert(0, str(Path.cwd()))
    m = _migrate_module(Path(a.flr))
    from native_runner.training.v4.factory import build_production_model_v4
    from native_runner.training.v4.checkpoint import CHECKPOINT_SCHEMA_V4, checkpoint_contract
    old_model = build_production_model_v4()  # 15.535.86 catalogs, capacity 429
    payload = torch.load(a.ckpt, map_location="cpu")
    if payload.get("schema") != CHECKPOINT_SCHEMA_V4 or payload.get("contract") != checkpoint_contract(old_model):
        raise ValueError("source checkpoint does not match the 15.535.86 V4 contract")
    old_model.load_state_dict(payload["model_state_dict"], strict=True)
    keys = m._keys(old_model)
    Path(a.out).write_text(json.dumps({"checkpoint_id": payload.get("checkpoint_id"), "keys": keys}), encoding="utf-8")
    print(json.dumps({"dumped": a.out, "checkpoint_sha256": sha(a.ckpt), "rows": {k: len(v) for k, v in keys.items()},
                      "torch": torch.__version__}))


def cmd_migrate(a):
    """FL-Royale's 16.635 step (migrate_checkpoint.py --old-keys, forms16 on), with a weights-only load."""
    torch = _safe_torch()
    flr = Path(a.flr)
    sys.path.insert(0, str(flr / "research/v16635/tools"))
    sys.path.insert(0, str(Path.cwd()))
    m = _migrate_module(flr)
    import forms16
    forms16.install()
    import fl16
    from native_runner.training.v4.checkpoint import save_actor_critic_checkpoint
    dumped = json.loads(Path(a.keys).read_text(encoding="utf-8"))
    payload = torch.load(a.ckpt, map_location="cpu")
    if payload.get("checkpoint_id") != dumped["checkpoint_id"]:
        raise ValueError("--keys was dumped from a different checkpoint")
    built = fl16.build(Path(a.workspace))
    new_model = fl16.build_model(built["catalogs"])
    state, report = m.migrate(None, payload["model_state_dict"], new_model, old_keys=dumped["keys"])
    new_model.load_state_dict(state, strict=True)
    for attr in ("ppo_gate_temperature", "ppo_action_temperature", "ppo_continue_temperature"):
        if payload.get(attr) is not None:
            getattr(new_model, "set_" + attr)(float(payload[attr]))
    # Same call and extra as FL-Royale's General migration (update_step 0, stage "imitation"), plus the source hash.
    save_actor_critic_checkpoint(
        a.out, new_model, update_step=0, training_stage="imitation",
        gamma_per_decision=float(payload.get("gamma_per_decision", 0.99)),
        extra={"migrated_from": str(a.ckpt), "source_checkpoint_id": payload.get("checkpoint_id"),
               "source_checkpoint_sha256": sha(a.ckpt), "source_update_step": payload.get("update_step"),
               "source_training_stage": payload.get("training_stage"),
               "target_content": built["card_specs"].source_release, "migration": report,
               "forms16": True, "next_epoch": 0, "next_group": 0,
               "child_archetype_capacity": new_model.config.child_archetype_count,
               "ability_capacity": new_model.config.ability_vocab_size},
    )
    summary = {"out": a.out, "sha256": sha(a.out), "params": sum(x.numel() for x in new_model.parameters()),
               "catalog_ids": {k: v.catalog_id for k, v in built["catalogs"].items()},
               **{k: v for k, v in report.items() if k != "remapped"},
               "remapped": report["remapped"]}
    Path(a.out + ".migration.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps(summary, indent=1))


def cmd_compare(a):
    torch = _safe_torch()
    pa, pb = torch.load(a.a, map_location="cpu"), torch.load(a.b, map_location="cpu")
    sa, sb = pa["model_state_dict"], pb["model_state_dict"]
    diff = [k for k in sa if k not in sb or sa[k].shape != sb[k].shape or not torch.equal(sa[k], sb[k])]
    out = {"same_names": sorted(sa) == sorted(sb), "tensors": len(sa), "differing": len(diff), "first": diff[:20],
           "same_contract": pa.get("contract") == pb.get("contract"),
           "catalog_ids_a": (pa.get("contract") or {}).get("catalog_ids"),
           "catalog_ids_b": (pb.get("contract") or {}).get("catalog_ids"),
           "migration_a": {k: v for k, v in ((pa.get("extra") or {}).get("migration") or {}).items() if k != "remapped"},
           "migration_b": {k: v for k, v in ((pb.get("extra") or {}).get("migration") or {}).items() if k != "remapped"}}
    if a.rows:
        # Which tensors differ only by catalog-indexed rows vs the rest (for General vs the specialist: all differ).
        out["shapes_equal"] = all(sa[k].shape == sb[k].shape for k in sa if k in sb)
    print(json.dumps(out, indent=1, default=str))


def cmd_keyscmp(a):
    ka = json.loads(Path(a.a).read_text(encoding="utf-8"))["keys"]
    kb = json.loads(Path(a.b).read_text(encoding="utf-8"))["keys"]
    out = {"groups_equal": {g: ka.get(g) == kb.get(g) for g in sorted(set(ka) | set(kb))}}
    out["all_equal"] = all(out["groups_equal"].values())
    print(json.dumps(out, indent=1))
    if not out["all_equal"]:
        raise SystemExit(1)


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("inspect"); s.add_argument("--ckpt", required=True); s.add_argument("--out", required=True)
    s.set_defaults(fn=cmd_inspect)
    s = sub.add_parser("keys"); s.add_argument("--ckpt", required=True); s.add_argument("--out", required=True)
    s.add_argument("--flr", required=True); s.set_defaults(fn=cmd_keys)
    s = sub.add_parser("migrate")
    for x in ("--ckpt", "--keys", "--workspace", "--flr", "--out"):
        s.add_argument(x, required=True)
    s.set_defaults(fn=cmd_migrate)
    s = sub.add_parser("compare"); s.add_argument("--a", required=True); s.add_argument("--b", required=True)
    s.add_argument("--rows", action="store_true"); s.set_defaults(fn=cmd_compare)
    s = sub.add_parser("keyscmp"); s.add_argument("--a", required=True); s.add_argument("--b", required=True)
    s.set_defaults(fn=cmd_keyscmp)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
