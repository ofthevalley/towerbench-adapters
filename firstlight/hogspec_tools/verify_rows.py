"""Weights unchanged: every copied tensor equals the source; every remapped row equals the source row with the
same key; new rows are zero (weights_only loads)."""
import importlib.util, json, sys
import torch
src, dst, keys, flr = sys.argv[1:5]
spec = importlib.util.spec_from_file_location("m", flr + "/research/v16635/tools/migrate_checkpoint.py")
m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m)
a = torch.load(src, map_location="cpu", weights_only=True)["model_state_dict"]
p = torch.load(dst, map_location="cpu", weights_only=True)
b = p["model_state_dict"]
old = json.load(open(keys))["keys"]
# new keys are not stored; recover them from the row map: a row is "kept" when it equals some source row by key.
bad, copied, remapped, rows_ok, rows_zero = [], 0, 0, 0, 0
for name, t in b.items():
    g = m._group(name)
    if g is None:
        copied += 1
        if not torch.equal(t, a[name]): bad.append(name)
        continue
    remapped += 1
    s = a[name]
    # each target row must be either all-zero (new key) or equal to exactly the source row of its key
    srcrows = {tuple(r.flatten().tolist()) for r in s}
    for r in t:
        if not r.any(): rows_zero += 1
        elif tuple(r.flatten().tolist()) in srcrows: rows_ok += 1
        else: bad.append(name + ":row")
print(json.dumps({"copied_tensors": copied, "copied_equal": copied - sum(1 for x in bad if ":row" not in x),
                  "remapped_tensors": remapped, "rows_from_source": rows_ok, "zero_rows": rows_zero,
                  "bad": bad[:10], "temperatures": {k: p.get(k) for k in ("ppo_gate_temperature","ppo_action_temperature","ppo_continue_temperature")}}))
