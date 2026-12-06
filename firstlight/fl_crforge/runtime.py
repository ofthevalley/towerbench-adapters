"""Where FirstLight's V4 code and model live, and the one relaxation the adapter needs to load it.

The adapter runs FirstLight's V4 model through the same pieces FL-Royale's 16.635 server uses:
the numpy port of FirstLight CR's tensorizer and decoder (``mobile-semantics``, logic identical to
FirstLight_CR's ``native_runner/training/v4``), the 16.635 card catalogue, and the ONNX export of the
General checkpoint with its vocabulary migrated to 16.635 (``general16635forms``; weights unchanged).

``FL_BUNDLE`` points at a folder holding (built from an FL-Royale checkout):

    mobile-semantics/              FL-Royale research/v16635/server16635/mobile-semantics
    competitive_v2/, competitive/  the 16.635 card package it loads (beside mobile-semantics)
    model/general.onnx             research/v16635/server16635/onnx_v2/v4_general16635forms_fullshape_uint8_embedded.onnx
    model/schema.json              research/mobile_inference/production_tensor_schema_uint8.json
    model/binding.json             research/runtime_fallback/binding_fullshape_uint8.json

By default it is FL-Royale's own checkout (``FL_HOME``), laid out as in the repository.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

FL_HOME = Path(os.environ.get("FL_HOME", "FL-Royale"))
BUNDLE = os.environ.get("FL_BUNDLE")
if BUNDLE:
    BUNDLE = Path(BUNDLE)
    SEMANTICS = BUNDLE / "mobile-semantics"
    SERVER = BUNDLE
    MODEL = BUNDLE / "model/general.onnx"
    SCHEMA = BUNDLE / "model/schema.json"
    BINDING = BUNDLE / "model/binding.json"
else:
    SERVER = FL_HOME / "research/v16635/server16635"
    SEMANTICS = SERVER / "mobile-semantics"
    MODEL = SERVER / "onnx_v2/v4_general16635forms_fullshape_uint8_embedded.onnx"
    SCHEMA = FL_HOME / "research/mobile_inference/production_tensor_schema_uint8.json"
    BINDING = FL_HOME / "research/runtime_fallback/binding_fullshape_uint8.json"
MODEL_SHA256 = "1e0464cfc8f78776e1f480bc9535d266d4e7f34b7e5bc277f775a8d7fe9d9a53"
# FirstLight's three V4 checkpoints on main, as FL-Royale exports them for 16.635 (same inputs, same decoder;
# vocabulary migrated, weights unchanged). FL_MODEL or FirstLightBot(model=...) picks one.
MODELS = {"general": "v4_general16635forms_fullshape_uint8_embedded.onnx",
          "il": "v4_il16635forms_fullshape_uint8_embedded.onnx",
          "active_il": "v4_active_il16635forms_fullshape_uint8_embedded.onnx"}
MODEL_SHA256S = {"general": MODEL_SHA256,
                 "il": "4b494a190e4930ecfe16434e45b1931e612532f0d0b1fffd0e42649767f3c491",
                 "active_il": "062d28b5cb5d924caccf78a39b8ba8bdfa201bd681c516b5b7fb51f0fa97ac15"}


def model_path(name: str = "general") -> Path:
    if name not in MODELS:
        raise ValueError(f"model is one of {sorted(MODELS)}, got {name!r}")
    return (BUNDLE / "model" / f"{name}.onnx") if BUNDLE else (SERVER / "onnx_v2" / MODELS[name])
DATA = Path(__file__).resolve().parent.parent / "data"

for p in (str(SERVER), str(SEMANTICS)):
    if p not in sys.path:
        sys.path.insert(0, p)

from native_runner import contracts as _C  # noqa: E402

# FirstLight's contracts carry a provenance record per field ("which native field proved this").
# The tensorizer never reads them, and crforge has no native fields to cite, so the adapter builds
# observations without them; these checks are relaxed exactly as rf_eval/rs_obs.py does for RoyaleSim.
_C._validate_domains = lambda *a, **k: None
_C._require_presence_evidence = lambda *a, **k: None
_C.SemanticProvenanceV1.validate_fields = lambda *a, **k: None
_orig_sp = _C._semantic_provenance
_C._semantic_provenance = lambda value, expected, *, label: (
    _C.SemanticProvenanceV1.unknown_all(expected) if value is None else _orig_sp(value, expected, label=label))


def load_json(path: Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def idmaps() -> dict:
    return load_json(DATA / "idmaps.json")
