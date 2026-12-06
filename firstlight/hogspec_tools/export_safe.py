"""Run FL-Royale's research/v16635/tools/export16_onnx.py unchanged, with every torch.load forced to
weights_only=True (the exporter's checkpoint reader asks for weights_only=False).

    python -I export_safe.py FLR WS16 CKPT OUT_DIR NAME        (cwd = FirstLight_CR root; FL_BUILD_CONFIG set)
"""
import runpy
import sys
from pathlib import Path

import torch

_orig = torch.load


def _load(*a, **k):
    k["weights_only"] = True
    return _orig(*a, **k)


torch.load = _load
flr = Path(sys.argv[1]).resolve()
script = flr / "research/v16635/tools/export16_onnx.py"
sys.argv = [str(script)] + sys.argv[2:]
sys.path.insert(0, str(Path.cwd()))
runpy.run_path(str(script), run_name="__main__")
