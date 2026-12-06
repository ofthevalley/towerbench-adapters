"""Load the cr-rl-public checkpoint with weights_only=True (no upstream code) and print its payload summary.
Usage: python -I inspect_ckpt.py <ckpt> [out.json]"""
import json
import sys

import torch

st = torch.load(sys.argv[1], map_location="cpu", weights_only=True)
sd = st["model"]
summary = {
    "top_keys": sorted(st.keys()),
    "step": st.get("step"), "kind": st.get("kind"),
    "n_tensors": len(sd), "n_params": int(sum(v.numel() for k, v in sd.items() if v.is_floating_point() and k not in ("noop_bias",))),
    "dtypes": sorted({str(v.dtype) for v in sd.values()}),
    "noop_bias": float(sd["noop_bias"]) if "noop_bias" in sd else None,
    "buffers_like": [k for k in sd if "running" in k or "num_batches" in k][:4],
    "ext_keys": [k for k in sd if k.startswith("ext_")],
    "priv_keys": [k for k in sd if k.startswith("priv_")][:6],
    "cfg": st.get("cfg"),
}
for k in ("ext_ab.weight", "ext_extra.weight", "ext_hand.weight", "ext_opp.weight", "ext_ent.weight"):
    if k in sd:
        summary.setdefault("ext_absmax", {})[k] = float(sd[k].abs().max())
txt = json.dumps(summary, indent=1, default=str, ensure_ascii=False)
if len(sys.argv) > 2:
    open(sys.argv[2], "w", encoding="utf-8").write(txt)
print(txt[:3000])
