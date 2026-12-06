"""Summarises run_games.py outputs: per file, Buttercup's score, crowns, plays and leak per minute, timing.

Usage: python summarize.py out/sweep_*.jsonl [--human out/human_rates.json]
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np


def summarize(path: Path) -> dict:
    recs = [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = []
    for r in recs:
        seat = 0 if r["seats"][0].startswith("buttercup") else 1
        st = r["bot_stats"][seat] or {}
        mins = max(1, st.get("ticks", r["end_tick"])) * 50 / 60000
        sc = r["score_seat0"]
        score = None if sc is None else (sc if seat == 0 else 1 - sc)
        rows.append({"score": score, "crowns_for": r["crowns"][seat], "crowns_against": r["crowns"][1 - seat],
                     "plays_pm": st.get("given_plays", 0) / mins, "leak_pm": st.get("leak_elixir", 0.0) / mins,
                     "calls": st.get("model_calls", 0), "p_play": st.get("p_play_sum", 0) / max(1, st.get("model_calls", 1)),
                     "illegal": r["illegal"][seat], "errors": r["bot_errors"][seat], "abilities": st.get("given_abilities", 0),
                     "ms_mean": r["latency_ms"][seat]["mean"], "ms_p95": r["latency_ms"][seat]["p95"],
                     "ms_max": r["latency_ms"][seat]["max"], "model_ms_mean": st.get("model_ms_mean"),
                     "model_ms_p95": st.get("model_ms_p95"), "model_ms_max": st.get("model_ms_max"),
                     "late": r["late"][seat], "fault": r["fault"], "minutes": mins})
    a = lambda k: np.array([x[k] for x in rows if x[k] is not None], float)  # noqa: E731
    sc = a("score")
    return {"file": path.name, "games": len(rows), "score": float(sc.sum()), "score_rate": float(sc.mean()) if len(sc) else None,
            "wins": int((sc == 1).sum()), "draws": int((sc == 0.5).sum()), "losses": int((sc == 0).sum()),
            "crowns_for": float(a("crowns_for").mean()), "crowns_against": float(a("crowns_against").mean()),
            "plays_per_min": float(a("plays_pm").mean()), "leak_per_min": float(a("leak_pm").mean()),
            "p_play_per_call": float(a("p_play").mean()), "abilities": int(a("abilities").sum()),
            "illegal": int(a("illegal").sum()), "errors": int(a("errors").sum()),
            "faults": sum(x["fault"] is not None for x in rows),
            "decision_ms_mean": float(a("ms_mean").mean()), "decision_ms_p95_max": float(a("ms_p95").max()),
            "decision_ms_max": float(a("ms_max").max()),
            "model_ms_mean": float(a("model_ms_mean").mean()) if len(a("model_ms_mean")) else None,
            "model_ms_p95_max": float(a("model_ms_p95").max()) if len(a("model_ms_p95")) else None,
            "model_ms_max": float(a("model_ms_max").max()) if len(a("model_ms_max")) else None,
            "late": int(a("late").sum())}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("files", nargs="+")
    ap.add_argument("--json")
    a = ap.parse_args()
    out = [summarize(Path(f)) for f in a.files]
    cols = ["file", "games", "wins", "draws", "losses", "crowns_for", "crowns_against", "plays_per_min",
            "leak_per_min", "p_play_per_call", "illegal", "errors", "decision_ms_mean", "model_ms_mean",
            "model_ms_p95_max", "model_ms_max"]
    print(" | ".join(cols))
    for o in out:
        print(" | ".join(f"{o[c]:.2f}" if isinstance(o[c], float) else str(o[c]) for c in cols))
    if a.json:
        Path(a.json).write_text(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
