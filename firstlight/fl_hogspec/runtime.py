"""Where the Hog 2.6 specialist 2 model lives. Everything else (FirstLight's V4 tensorizer and decoder in
FL-Royale's numpy port, the 16.635 card package, the ONNX input schema and binding) is General's, from
``FL_BUNDLE`` through ``fl_crforge.runtime``, unchanged: the specialist has General's architecture, inputs and
decoder, and its export has General's binding (``same_general_binding`` in the export record).

``HS_BUNDLE`` points at a folder holding:

    model/hog26_s2.onnx            the 16.635 vocabulary export of checkpoints/2_6hog_expert/hog26-specialist2.pt
    source_manifest_hogspec.json   provenance (source commit and hashes, migration and export records)

Made by ``hogspec_tools/`` (migrate_hogspec.py + export_safe.py, see NOTES.md).
"""
from __future__ import annotations

import hashlib
import os
from pathlib import Path

NAME = "hog26_s2"
SOURCE_REPO = "github.com/Jaasssoooonnnnn/FirstLight_CR"
SOURCE_COMMIT = "4c82496ad5af49a3c7ea2392f26ff7bac33d9707"
SOURCE_FILE = "checkpoints/2_6hog_expert/hog26-specialist2.pt"
SOURCE_SHA256 = "dcd4f272f7c2277c32a6008a489d2995bf4d507a80053ac04140673d43976186"
MIGRATED_SHA256 = "c3d387a32d870646e50ffdb48d497264757b03321d5ee2fed2f7abb404c2d809"
MODEL_SHA256 = "5627e48c403aa5405370cf74721e3ea8aeb7b1b97a860269abf92f0caa9a0a01"

# The deck it was trained with (FirstLight_CR docs/training_history.md section 5 and checkpoints/README.md; tower
# troop not recorded upstream, Tower Princess as FirstLight's default), as crforge rows and forms. Pool deck 3.
TRAINING_DECK = {"Cannon": "evo", "Skeletons": "evo", "Musketeer": "hero", "HogRider": "normal",
                 "Fireball": "normal", "IceGolemite": "normal", "IceSpirits": "normal", "Log": "normal"}

BUNDLE = Path(os.environ["HS_BUNDLE"]) if os.environ.get("HS_BUNDLE") else None


def model_path() -> Path:
    if BUNDLE is None:
        raise RuntimeError("set HS_BUNDLE to the Hog specialist bundle")
    return BUNDLE / "model" / f"{NAME}.onnx"


def model_sha256() -> str:
    return hashlib.sha256(model_path().read_bytes()).hexdigest()
