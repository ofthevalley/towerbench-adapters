"""Build one observation from a labelled replay row and run one forward, with a full traceback (debug)."""
import json, sys, traceback
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import crrl_crforge as CR
import torch
ds = Path(sys.argv[1]); tables = sys.argv[2]
meta = json.loads((ds / "metadata.json").read_text())
L = CR.Layout(meta["schema"], meta["vocabulary"]["names"])
net, cfg = CR.load_model(device="cpu")
S = CR.Static(L, meta["vocabulary"]["buff_names"], tables, net=net, cfg=cfg)
f = sorted((ds / "battles").glob("*.npz"))[0]
z = np.load(f)
r = int(np.flatnonzero(z["seats"] == 0)[200])
h = z["header"][r]; ents = z["entities"][z["offsets"][r]:z["offsets"][r + 1]]
mask = np.unpackbits(z["masks"][r], count=L.first_ability + 2).astype(bool)
ad = CR.SeatAdapter(S); ad.p = 0
o, hand, abil, st = ad.build(h, ents, mask)
for k in S.keys + ["pl"]:
    print(k, np.asarray(o[k]).shape, np.asarray(o[k]).dtype, "spec", S.spec.get(k))
try:
    ad.state = net.init_state(1, "cpu")
    with torch.inference_mode():
        out, st2 = net(ad._tensors(o), ad.state)
    print("ok", out["card"])
except Exception:
    traceback.print_exc()
