"""Migrate Everlight (FirstLight `yes-delay`, 15.535.86 catalogs) to the 16.635 catalogs, as General was.

Two processes, because the stock and the 16.635 catalogs cannot share one:

  1. stock (cwd = the yes-delay checkout, FirstLight's venv):
       python -X utf8 migrate_everlight.py keys --ckpt EVERLIGHT.pt --out keys.json
     builds Everlight's architecture on its own 15.535.86 catalogs, loads the checkpoint strictly
     (FirstLight's own contract check), and writes the row key of every catalog-indexed table.
  2. 16.635 (the staged `native_runner_ev` package, see stage_everlight.py):
       python -X utf8 migrate_everlight.py migrate --bundle BUNDLE --ckpt EVERLIGHT.pt --keys keys.json --out OUT.pt
     builds the same architecture on the 16.635 catalogs (archetype capacity 480, ability vocabulary 32, as for
     General) and remaps the rows by key with FL-Royale's `migrate()` (research/v16635/tools/migrate_checkpoint.py).
     Weights are unchanged; rows for keys new in 16.635 start at zero, exactly as in General's migration.

The output keeps the checkpoint's schema with the 16.635 contract, `update_step` and the PPO temperatures and
the inference settings (`extra.delay_policy`, `inference_delay_offset_max_ms`) of the source.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
from dataclasses import asdict, replace
from pathlib import Path

FL_TOOLS = Path(os.environ.get("FL_HOME", "FL-Royale")) / "research/v16635/tools"


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _migrate_module():
    import importlib.util
    spec = importlib.util.spec_from_file_location("fl_migrate_checkpoint", FL_TOOLS / "migrate_checkpoint.py")
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def cmd_keys(a):
    import torch
    sys.path.insert(0, str(Path.cwd()))
    from native_runner.training.v4.checkpoint import model_config_from_contract, read_actor_critic_checkpoint, \
        restore_actor_critic_checkpoint
    from native_runner.training.v4.factory import build_production_model_v4
    payload = read_actor_critic_checkpoint(a.ckpt, map_location="cpu")
    model = build_production_model_v4(config=model_config_from_contract(payload["contract"]))
    restore_actor_critic_checkpoint(payload, model, restore_rng=False)   # strict, contract checked
    keys = _migrate_module()._keys(model)
    Path(a.out).write_text(json.dumps({"checkpoint_id": payload["checkpoint_id"], "checkpoint_sha256": sha(a.ckpt),
                                       "keys": keys}), encoding="utf-8")
    print(json.dumps({"keys": {k: len(v) for k, v in keys.items()},
                      "params": sum(p.numel() for p in model.parameters()), "torch": torch.__version__}))


def cmd_migrate(a):
    import torch
    sys.path.insert(0, str(Path(a.bundle).resolve()))
    from native_runner_ev.training.v4.checkpoint import model_config_from_contract, read_actor_critic_checkpoint, \
        checkpoint_contract, CHECKPOINT_SCHEMA_V4
    from native_runner_ev.training.v4.factory import build_production_model_v4
    from native_runner_ev.training.v4.config import ModelConfigV4
    dumped = json.loads(Path(a.keys).read_text(encoding="utf-8"))
    payload = read_actor_critic_checkpoint(a.ckpt, map_location="cpu")
    if payload["checkpoint_id"] != dumped["checkpoint_id"] or sha(a.ckpt) != dumped["checkpoint_sha256"]:
        raise ValueError("keys were dumped from another checkpoint")
    base = ModelConfigV4()   # staged defaults: the 16.635 capacities
    config = replace(model_config_from_contract(payload["contract"]),
                     child_archetype_count=base.child_archetype_count, ability_vocab_size=base.ability_vocab_size)
    model = build_production_model_v4(config=config)
    state, report = _migrate_module().migrate(None, payload["model_state_dict"], model, old_keys=dumped["keys"])
    model.load_state_dict(state, strict=True)
    out = {
        "schema": CHECKPOINT_SCHEMA_V4, "checkpoint_id": payload["checkpoint_id"] + "-16635",
        "contract": checkpoint_contract(model), "model_state_dict": model.state_dict(),
        "update_step": payload["update_step"], "training_stage": payload["training_stage"],
        "gamma_per_decision": payload.get("gamma_per_decision"), "gae_lambda": payload.get("gae_lambda"),
        "ppo_gate_temperature": payload["ppo_gate_temperature"],
        "ppo_action_temperature": payload["ppo_action_temperature"],
        "ppo_continue_temperature": payload.get("ppo_continue_temperature", 1.0),
        "optimizer_state_dict": None, "scheduler_state_dict": None, "grad_scaler_state_dict": None,
        "torch_rng_state": None, "cuda_rng_state_all": None,
        "extra": {**(payload.get("extra") or {}), "migrated_from": Path(a.ckpt).name,
                  "source_checkpoint_sha256": dumped["checkpoint_sha256"],
                  "source_checkpoint_id": payload["checkpoint_id"],
                  "migration": {k: v for k, v in report.items() if k != "remapped"},
                  "capacities": {"child_archetype_count": config.child_archetype_count,
                                 "ability_vocab_size": config.ability_vocab_size}},
    }
    torch.save(out, a.out)
    print(json.dumps({"out": str(a.out), "sha256": sha(a.out), "params": sum(p.numel() for p in model.parameters()),
                      "catalog_ids": out["contract"]["catalog_ids"],
                      **{k: v for k, v in report.items() if k != "remapped"}}, indent=1))


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    k = sub.add_parser("keys")
    k.add_argument("--ckpt", required=True)
    k.add_argument("--out", required=True)
    k.set_defaults(fn=cmd_keys)
    m = sub.add_parser("migrate")
    m.add_argument("--bundle", required=True)
    m.add_argument("--ckpt", required=True)
    m.add_argument("--keys", required=True)
    m.add_argument("--out", required=True)
    m.set_defaults(fn=cmd_migrate)
    a = p.parse_args()
    a.fn(a)


if __name__ == "__main__":
    main()
