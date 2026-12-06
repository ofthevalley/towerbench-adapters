"""RoyaleFish specialist entries for the TowerBench specialist board: one model, its one deck.

Two specialists, each through the adapter of its family. Nothing here changes how an input is built: the
12m specialist goes through ``rf_crforge.RoyaleFishAdapter`` and the V4 specialist through
``rf_v4.bot.RoyaleFishV4Bot`` (translator, tensorizer, decoder unchanged). The only differences from the
generalist entries are the checkpoint (path and pinned hash), the deck guard, and, for the 12m specialist, the
command-delay constant RoyaleFish's own encoder uses (``LAND``), declared per model below.

    spec-rf-hog26-v1881     RoyaleFish models/A-hog26-v1881.pt, V4 (17.5M, yes-delay Everlight architecture,
                            same contract as B-general-v275), Hog 2.6 (pool deck 3)
    spec-rf-mgiant-v3634    RoyaleFish models/H-minion-giant-28-lightning-v3634.pt, 12.67M RLB (same format and
                            loader as B-general-12m-424k), Minion Giant 2.8 Lightning (pool deck 9)

The generalist entries (B-general-12m-424k through ``rf.py``, B-general-v275 through ``rf_v4.py``) do not import
this file, and this file edits neither ``rf_crforge.py`` nor ``rf_v4/`` (so their recorded adapter hashes stay).
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
SPEC_DECKS = HERE / "spec_decks.json"
VERSION = "0.1.0"


def spec_decks() -> dict:
    return json.loads(SPEC_DECKS.read_text(encoding="utf-8"))["entries"]


def sha256_file(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def deck_key(cards, slots) -> tuple:
    """A deck as a set of (crforge row, form bits): slot order does not matter."""
    return tuple(sorted((str(c), int(s)) for c, s in zip(cards, slots)))


def check_deck(entry_id: str, cards, slots, slot_bits: dict) -> None:
    """Raise if a specialist is seated with any deck but its own (a scheduling error, never played through)."""
    d = spec_decks()[entry_id]["deck"]["crforge"]
    want = deck_key(d["cards"], [slot_bits[f] for f in d["forms"]])
    got = deck_key(cards, slots)
    if want != got:
        raise ValueError(f"{entry_id} plays only its own deck {want}; seated with {got}")


# ---------------------------------------------------------------------------------------- 12m (RLB) specialist
def load_model_12m(ckpt: str | Path, sha256: str):
    """The 12.67M RLB checkpoint, loaded exactly as rf_crforge.load_model loads B-general-12m-424k (RoyaleFish's
    rf_eval/play.py path: league_common.RLB + grow, meta.json of royalefish12m), from an explicit path with its hash
    pinned. torch.load(weights_only=True) only."""
    import torch
    import rf_crforge as RC
    from league_common import RLB, grow

    got = sha256_file(ckpt)
    if got != sha256:
        raise ValueError(f"checkpoint {ckpt} hash {got} differs from the pin {sha256}")
    torch.set_num_threads(int(os.environ.get("RF_THREADS", "1")))
    meta = json.load(open(RC.RF / "royalefish12m/meta.json"))
    sd = torch.load(str(ckpt), map_location="cpu", weights_only=True)
    m = RLB(len(meta["vocab"]), meta["units"], meta["g_w"], float(sd["tau"]))
    m.load_state_dict(grow(sd, meta["units"], meta["grow"]))
    m.eval()
    assert meta["vocab"] == RC.P.VOCAB, "RoyaleFish's checkpoint vocabulary differs from royalesim's catalogue"
    return m


def adapter_12m_class():
    import rf_crforge as RC

    class SpecAdapter12m(RC.RoyaleFishAdapter):
        """rf_crforge.RoyaleFishAdapter with RoyaleFish's command-delay constant set per model.

        RoyaleFish's encoder (training/league.py worker encode) uses one constant, ``LAND = rl_env.COMMAND_DELAY``:
        the model's clock is ``tick + LAND``, an enemy play enters the history ``LAND`` ticks after it was given
        (when it lands), and history ages count from there. rf_crforge.py has it as the module constant ``LAND``
        (20, B-general-12m-424k's setting). This subclass runs the unchanged adapter code with the constant of
        its own model for the duration of its own call (the runner calls bots one at a time)."""

        name = "royalefish_spec_12m"
        version = "0.1.0"

        def __init__(self, static, model, seed=0, land=RC.LAND, **kw):
            super().__init__(static, model, seed=seed, **kw)
            self.land = int(land)
            self.stats["land"] = self.land

        def act(self, F, seat, mask, e=0, first_ability=2305):
            old = RC.LAND
            RC.LAND = self.land
            try:
                return super().act(F, seat, mask, e, first_ability)
            finally:
                RC.LAND = old

        def encode(self, F, seat, e=0):      # also when called alone (the audit)
            old = RC.LAND
            RC.LAND = self.land
            try:
                return super().encode(F, seat, e)
            finally:
                RC.LAND = old

    return SpecAdapter12m


# ---------------------------------------------------------------------------------------- V4 specialist
_V4 = {}


def policy_v4(ckpt: str | Path, sha256: str, device="cpu", threads=1):
    """A V4 checkpoint loaded by RoyaleFish's framework (load_policy_v4: architecture from the checkpoint's own
    contract, temperatures and delay policy from the checkpoint), one per process, path and device. The hash is
    pinned; read_actor_critic_checkpoint loads with weights_only=True."""
    import torch
    from rf_v4 import runtime as RT  # noqa: F401  (puts the V4 runtime on sys.path, relaxes provenance checks)
    from rf_native_runner.training.v4.policy_session import load_policy_v4

    key = (str(ckpt), str(device), threads)
    if key not in _V4:
        torch.set_num_threads(threads)
        try:
            torch.set_num_interop_threads(1)
        except RuntimeError:
            pass
        got = sha256_file(ckpt)
        if got != sha256:
            raise ValueError(f"checkpoint {ckpt} hash {got} differs from the pin {sha256}")
        _V4[key] = load_policy_v4(Path(ckpt), device=torch.device(device))
    return _V4[key]


def bot_v4_class():
    from rf_v4 import bot as B
    from rf_v4.translate import SeatTranslator, maps
    from rf_native_runner.contracts import EpisodeConfigV1
    from rf_native_runner.training.v4.factory import build_episode_tensorizer_v4, production_semantic_bundle
    from rf_native_runner.training.v4.policy_session import PolicySessionV4

    class SpecV4Bot(B.RoyaleFishV4Bot):
        """rf_v4.bot.RoyaleFishV4Bot with another checkpoint. The constructor is RoyaleFishV4Bot's, line for line,
        except that the policy is the given checkpoint's (``loaded``) instead of v275's. Decisions, the pending
        commands it feeds back and the action mapping are the parent's methods."""

        version = "0.1.0"

        def __init__(self, vector, seat, decks, slots, loaded, episode_id="crforge", seed=0, device="cpu"):
            self.seat = seat
            self.s = vector.schema
            voc = vector.metadata["vocabulary"]
            self.tr = SeatTranslator(self.s, voc["names"], voc["buff_names"], seat, decks, slots, episode_id)
            m = maps()
            ids = [tuple(m["deck_card"][n] for n in decks[o]) for o in (0, 1)]
            forms = [tuple(int(f) & 3 for f in slots[o]) for o in (0, 1)]
            bundle = production_semantic_bundle()
            dropped = 0
            for o in (0, 1):
                fo = list(forms[o])
                for k, cid in enumerate(ids[o]):
                    spec = bundle.card_specs.get(cid)
                    if fo[k] & 2 and (spec is None or len(spec.ability_ids) != 1
                                      or spec.ability_ids[0] not in bundle.ability_specs):
                        fo[k] &= ~2
                        dropped += 1
                forms[o] = tuple(fo)
            episode = EpisodeConfigV1(ruleset_id="crforge-16635", deck0=ids[0], deck1=ids[1], seed=0,
                                      tags={"deck0_form_availability": forms[0], "deck1_form_availability": forms[1]})
            tensorizer = build_episode_tensorizer_v4(episode, actor_owner=seat)
            tensorizer.reject_unknown_public_semantics = False
            self.loaded = loaded
            self.session = PolicySessionV4(self.loaded.model, tensorizer, device=device, sample=True)
            self.seed = int(seed)
            self.started = False
            self.issued = []
            self.issued_abilities = []
            self.stats = {"decisions": 0, "plays": 0, "abilities": 0, "off_mask": 0, "no_tile": 0, "dropped_second": 0,
                          "errors": 0, "last_error": None, "infer_ms": 0.0, "translate_ms": 0.0,
                          "hero_form_dropped": dropped}

    return SpecV4Bot
