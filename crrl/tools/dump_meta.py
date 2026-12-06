"""Dump crforge VectorBattle metadata (schema, vocabulary, buff names) for one ladder-config battle."""
import json
import sys

from towerbench import runner

v = runner.make_vector(1, sys.argv[1], sys.argv[2], False)
m = v.metadata
out = {"schema": m["schema"], "vocabulary": list(v.vocabulary), "buff_names": list(getattr(v, "buff_names", []) or []),
       "keys": sorted(m.keys()), "config": m.get("config")}
json.dump(out, open(sys.argv[3], "w"), indent=0, default=str)
print(sorted(m["schema"].keys()))
v.close()
