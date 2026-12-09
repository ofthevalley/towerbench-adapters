"""Loading the Light Probe checkpoint (v7_upd_300, remapped to the 16.635 catalogs, see adapters/lightprobe).

Same architecture and code as Everlight (fl_everlight, unchanged); only the weights differ. ``LP_MODEL`` points at
the remapped checkpoint. Its ``extra`` records no inference settings, so Everlight's are used: delay policy
``earliest`` and delay bins up to 200 ms (as the author's runtime and Everlight). The model has its own cache, so a
process that also plays Everlight keeps the two apart.
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

from fl_everlight import runtime as EV  # noqa: F401  (sets up native_runner_ev on sys.path, contract patches)

MODEL = Path(os.environ.get("LP_MODEL", "lightprobe/light_v7_16635.pt"))
MODEL_SHA256 = "ed921228f36e66c652c178be812c9749cff3188659781daab8397177c9274434"
SOURCE_SHA256 = "8c1da4ec171a65178de97de8ede12ed700844dafec3ca6af14d22dc60c38e3ba"   # HF v7_upd_300.pt
DELAY_POLICY = "earliest"
DELAY_MAX_MS = 200

_MODEL = {}


def model_sha256() -> str:
    return hashlib.sha256(MODEL.read_bytes()).hexdigest()


def load_model(threads: int = 1, device: str = "cpu"):
    if (threads, device) in _MODEL:
        return _MODEL[(threads, device)]
    import torch
    torch.set_num_threads(threads)
    try:
        torch.set_num_interop_threads(1)
    except RuntimeError:
        pass
    from native_runner_ev.training.v4.checkpoint import (model_config_from_contract, read_actor_critic_checkpoint,
                                                         restore_actor_critic_checkpoint)
    from native_runner_ev.training.v4.factory import build_production_model_v4
    sha = model_sha256()
    if sha != MODEL_SHA256:
        raise ValueError(f"Light Probe model hash {sha} differs from the pin")
    payload = read_actor_critic_checkpoint(MODEL, map_location=device)
    model = build_production_model_v4(device=device, config=model_config_from_contract(payload["contract"]))
    restore_actor_critic_checkpoint(payload, model, restore_rng=False)
    model.set_inference_delay_offset_max_ms(DELAY_MAX_MS)
    model.set_delay_policy(DELAY_POLICY)
    model.eval()
    _MODEL[(threads, device)] = model
    return model
