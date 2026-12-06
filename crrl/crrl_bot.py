"""cr-rl-public ppo_step724051358 as a TowerBench bot (towerbench.bots.PerSeatBot): one SeatAdapter per battle and seat.

Roster factory ``crrl_bot:make`` (this folder on sys.path), args: ``tables`` (crforge tables dir, 16.635.8),
``device`` (cpu / cuda; default TOWERBENCH_TORCH_DEVICE, else cpu), ``threads`` (torch threads, default 1).
The model decides at every crforge decision (5 ticks), its own step, with its LSTM state carried through the game.
"""
from __future__ import annotations

import hashlib
import os
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
if str(HERE) not in sys.path:
    sys.path.insert(0, str(HERE))
import crrl_crforge as CR  # noqa: E402
from towerbench.bots import PerSeatBot  # noqa: E402


class CrRl(PerSeatBot):
    def __init__(self, tables: str, device: str | None = None, threads: int = 1, checkpoint: str | None = None):
        super().__init__()
        d = device or os.environ.get("TOWERBENCH_TORCH_DEVICE", "cpu")
        self.device = "cuda" if d.startswith("cuda") else "cpu"
        if self.device == "cuda":
            import torch
            torch.backends.cudnn.allow_tf32 = False
            torch.backends.cuda.matmul.allow_tf32 = False
        self.tables = tables
        self.net, self.cfg = CR.load_model(checkpoint, device=self.device, threads=threads)
        self.adapter_sha = hashlib.sha256((HERE / "crrl_crforge.py").read_bytes()).hexdigest()

    def bind(self, vector, registry=None):
        self.vector = vector
        self.layout = CR.Layout.from_vector(vector)
        self.static = CR.Static(self.layout, list(vector.buff_names), self.tables, net=self.net, cfg=self.cfg,
                                device=self.device)

    def new_player(self, env, seat, game):
        ad = CR.SeatAdapter(self.static)
        ad.rng = game.rng
        return ad

    def player_act(self, player, env, seat):
        h, ents = CR.split_obs(self.vector.observations[env, seat], self.layout)
        return player.act(h, ents, self.vector.masks[env, seat], player.rng)

    def game_stats(self, env, seat):
        p = self.players.get((env, seat))
        if p is None:
            return None
        out = {k: (round(v, 3) if isinstance(v, float) else v) for k, v in p.stats.items() if isinstance(v, (int, float))}
        ms = p.model_ms[1:]
        if ms:
            import numpy as np
            a = np.asarray(ms)
            out.update(model_ms_mean=round(float(a.mean()), 2), model_ms_p95=round(float(np.percentile(a, 95)), 2),
                       model_ms_max=round(float(a.max()), 2))
        out["opp_elixir_est"] = round(float(p.trk.elixir), 2)
        return out

    def describe(self):
        gpu = None
        if self.device == "cuda":
            import torch
            gpu = torch.cuda.get_device_name(0)
        return {"kind": "cr-rl-public ppo_step724051358 (adapted)", "checkpoint_sha256": CR.CHECKPOINT_SHA256,
                "source": f"github.com/Superbaaaaber/cr-rl-public@{CR.SOURCE_COMMIT}, release weights-2026-10-31",
                "adapter_version": CR.ADAPTER_VERSION, "adapter_file_sha256": self.adapter_sha,
                "device": self.device, "gpu": gpu,
                "decoding": "every 5 ticks, stateful LSTM; card head policy_logits (no-op adjustment) sampled at "
                            "temperature 1, then placement head on the sampled card sampled at temperature 1 over "
                            "crforge's legal tiles (arena.Policy / InferEngine._sample); fp16 autocast on GPU as the "
                            "author's InferEngine, fp32 on CPU; the seat's generator"}


def make(**kw):
    return CrRl(**kw)
