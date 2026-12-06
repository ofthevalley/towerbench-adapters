"""Where Everlight's runtime lives, and loading the model.

``EV_BUNDLE`` points at a folder holding (see tools/stage_everlight.py and tools/migrate_everlight.py):

    native_runner_ev/            FirstLight `yes-delay` (Everlight's code) staged for 16.635, real PyTorch backend
    model/everlight16635.pt      Everlight with its catalogs migrated to 16.635 (weights unchanged)

The crforge -> ObservationV1 translation is General's (``fl_crforge.translate``, unchanged), so
``fl_crforge`` must be importable and ``FL_BUNDLE`` set as for General.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

BUNDLE = Path(os.environ.get("EV_BUNDLE", "everlight16635/bundle"))
MODEL = BUNDLE / "model" / "everlight16635.pt"
MODEL_SHA256 = "d906e131288f810b6409f6760b4b080dc66ba3ce42829ce89fe96db9d9e70965"
SOURCE_SHA256 = "39e3a6e9929227aea0ad9841c5aa050ac10fa0061b8aa969708331a0f73adf12"   # the published .pt

if str(BUNDLE) not in sys.path:
    sys.path.insert(0, str(BUNDLE))

from native_runner_ev import contracts as _C  # noqa: E402

# As for General (fl_crforge/runtime.py): provenance records are never tensorized and crforge has no
# native fields to cite, so the same checks are relaxed.
_C._validate_domains = lambda *a, **k: None
_C._require_presence_evidence = lambda *a, **k: None
_C.SemanticProvenanceV1.validate_fields = lambda *a, **k: None
_orig_sp = _C._semantic_provenance
_C._semantic_provenance = lambda value, expected, *, label: (
    _C.SemanticProvenanceV1.unknown_all(expected) if value is None else _orig_sp(value, expected, label=label))

_MODEL = {}


def model_sha256() -> str:
    return hashlib.sha256(MODEL.read_bytes()).hexdigest()


def load_model(threads: int = 1, device: str = "cpu"):
    """Everlight as FirstLight's ``load_policy_v4`` builds it: the architecture from the checkpoint's contract,
    a strict load with the contract checked against the 16.635 catalogs, the recorded inference settings
    (delay policy ``earliest``, delay bins up to 200 ms), eval mode. One per process."""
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
    from native_runner_ev.training.v4.decoding import DELAY_POLICY_SAMPLE
    from native_runner_ev.training.v4.factory import build_production_model_v4
    sha = model_sha256()
    if sha != MODEL_SHA256:
        raise ValueError(f"Everlight model hash {sha} differs from the pin")
    payload = read_actor_critic_checkpoint(MODEL, map_location=device)
    model = build_production_model_v4(device=device, config=model_config_from_contract(payload["contract"]))
    payload = restore_actor_critic_checkpoint(payload, model, restore_rng=False)
    extra = payload.get("extra") or {}
    if extra.get("inference_delay_offset_max_ms") is not None:
        model.set_inference_delay_offset_max_ms(int(extra["inference_delay_offset_max_ms"]))
    model.set_delay_policy(str(extra.get("delay_policy", DELAY_POLICY_SAMPLE)))
    model.eval()
    _MODEL[(threads, device)] = model
    return model
