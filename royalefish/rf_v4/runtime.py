"""Where RoyaleFish's V4 framework lives, and the relaxations the adapter needs to build observations.

B-general-v275 is a FirstLight-V4 actor-critic of the ``yes-delay`` (Everlight) architecture (LSTM 768,
5 spatial blocks of 128, 21 card runtime features with the actor's own pending command, delay-aware
legality), trained by RoyaleFish on its own 16.635 card package (``RoyaleFish/data_16635``). It runs on
RoyaleFish's V4 framework: FirstLight CR's ``native_runner`` (renamed ``rf_native_runner``) at branch ``yes-delay`` (d29716d) with
``RoyaleFish/patches/native_runner_16635.diff`` applied (applies cleanly) and ``data_16635`` installed as
``rf_native_runner/data/competitive``. The main-branch framework (rf_runtime2) refuses the checkpoint's
contract. The top-level README.md says how to build it.

    RF_V4_RUNTIME   folder holding that ``rf_native_runner`` (default: royalefish/v4rt beside this package)
    RF_HOME         the RoyaleFish checkout (models/B-general-v275.pt)
    RF_V4_CKPT      the checkpoint (default: $RF_HOME/models/B-general-v275.pt)

``translate.py`` is a copy of adapters/firstlight/fl_crforge/translate.py (see NOTES.md for its hash);
it only needs ``idmaps()`` from here.
"""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path

RUNTIME = Path(os.environ.get("RF_V4_RUNTIME", Path(__file__).resolve().parent.parent / "v4rt"))
RF_HOME = Path(os.environ.get("RF_HOME", Path(__file__).resolve().parent.parent / "upstream"))
CKPT = Path(os.environ.get("RF_V4_CKPT") or RF_HOME / "models/B-general-v275.pt")
CKPT_SHA256 = "fd756235ec2583f67672efd299091392713fbac4d506c6f3c8d5be6f55af781c"   # RoyaleFish 706c5c9 models/B-general-v275.pt
DATA = Path(__file__).resolve().parent / "data"

if str(RUNTIME) not in sys.path:
    sys.path.insert(0, str(RUNTIME))

from rf_native_runner import contracts as _C  # noqa: E402

# FirstLight's contracts carry a provenance record per field ("which native field proved this").
# The tensorizer never reads them, and crforge has no native fields to cite, so observations are built
# without them; relaxed exactly as adapters/firstlight/fl_crforge/runtime.py does.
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
