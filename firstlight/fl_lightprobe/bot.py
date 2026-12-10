"""One seat of Light Probe: Everlight's bot (fl_everlight.bot, unchanged) holding the Light Probe model."""
from __future__ import annotations

from fl_everlight import bot as EVB

from . import runtime as LP


class LightProbeBot(EVB.EverlightBot):
    def __init__(self, vector, seat, decks, slots, episode_id="crforge", threads=1, device="cpu",
                 decoding="argmax", seed=0):
        orig = EVB.RT.load_model
        EVB.RT.load_model = LP.load_model   # the parent builds its model through RT.load_model; one thread, so safe
        try:
            super().__init__(vector, seat, decks, slots, episode_id, threads, device, decoding=decoding, seed=seed)
        finally:
            EVB.RT.load_model = orig
