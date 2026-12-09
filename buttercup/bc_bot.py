"""Buttercup e8 as a TowerBench bot (towerbench.bots.PerSeatBot): one SeatAdapter per battle and seat.

Roster entry: {"id": "buttercup-e8", "factory": "bc_bot:make", "args": {"interval_ticks": 10}} with this folder on
sys.path. Buttercup by B).
"""
from __future__ import annotations

import hashlib
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import bc_crforge as BC  # noqa: E402
from towerbench.bots import PerSeatBot  # noqa: E402


class Buttercup(PerSeatBot):
    def __init__(self, interval_ticks: int = 10, threads: int = 1, frame: str | None = None,
                 aliases: bool = True, decoding: str = "sample"):
        super().__init__()
        self.decoding = decoding
        self.interval = int(interval_ticks)
        self.frame = frame or BC.FRAME
        self.aliases = aliases
        self.model, _ = BC.load_model(threads=threads)
        self.adapter_sha = hashlib.sha256((HERE / "bc_crforge.py").read_bytes()).hexdigest()

    def bind(self, vector, registry=None):
        self.vector = vector
        self.layout = BC.Layout.from_vector(vector)
        self.static = BC.Static(self.layout, model=self.model, frame=self.frame, aliases=self.aliases)

    def new_player(self, env, seat, game):
        ad = BC.SeatAdapter(self.static, interval_ticks=self.interval, decoding=self.decoding)
        ad.rng = game.rng
        return ad

    def player_act(self, player, env, seat):
        h, ents = BC.split_obs(self.vector.observations[env, seat], self.layout)
        return player.act(h, ents, self.vector.masks[env, seat], player.rng)

    def game_stats(self, env, seat):
        p = self.players.get((env, seat))
        if p is None:
            return None
        out = {k: v for k, v in p.stats.items() if isinstance(v, (int, float))}
        ms = p.model_ms[1:]           # the first call of a game is warm-up
        if ms:
            import numpy as np
            a = np.asarray(ms)
            out.update(model_ms_mean=round(float(a.mean()), 2), model_ms_p50=round(float(np.median(a)), 2),
                       model_ms_p95=round(float(np.percentile(a, 95)), 2), model_ms_max=round(float(a.max()), 2))
        return out

    def describe(self):
        return {"kind": "Buttercup e8 (adapted). Buttercup by B)", "checkpoint_sha256": BC.CHECKPOINT_SHA256,
                "source": f"huggingface.co/beeahk/buttercup-clash-royale-ai-model@{BC.SOURCE_SHA}",
                "adapter_version": BC.ADAPTER_VERSION, "adapter_file_sha256": self.adapter_sha,
                "frame": self.frame, "interval_ticks": self.interval, "aliases": self.aliases,
                "decoding": ("sample gate, then a legal hand card, then a legal tile (spatial_outcome_policy.choose "
                             "order), temperature 1, the seat's generator") if self.decoding == "sample" else
                            ("TowerBench test setting, not the author's: gate sampled at temperature 1 with the seat's "
                             "generator, then the card and the tile by argmax")}


def make(**kw):
    return Buttercup(**kw)
