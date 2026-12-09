"""Smoke: migrated Light Probe checkpoint through the Everlight adapter (model path + pin patched, delay policy earliest)."""
import sys, hashlib
from pathlib import Path
sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1] / "firstlight"))
import fl_everlight.runtime as rt
ck = Path(sys.argv.pop(1)).resolve()
rt.MODEL = ck
rt.MODEL_SHA256 = hashlib.sha256(ck.read_bytes()).hexdigest()
m = rt.load_model(threads=1, device="cpu")
m.set_delay_policy("earliest"); m.set_inference_delay_offset_max_ms(200)
from tests import smoke_everlight
smoke_everlight.main()
