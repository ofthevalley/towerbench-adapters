"""Probe: what RoyaleSim's state (the input of RoyaleFish's encoder) holds for the same decks as probe_crforge.

Uses RoyaleFish's own rl_env.Battle (RF_TABLE set, 20-tick command delay before reset, level 11), plays a
random affordable card or an open ability every 20 ticks, and dumps state_json every 10 ticks.
Usage: RF_HOME=... RF_TABLE=client160635007_20261103 python probe_royalesim.py out.jsonl
"""
import json, os, random, sys
RF = os.environ["RF_HOME"]
sys.path[:0] = [RF + "/training", RF + "/conversion", RF]
import rl_env  # noqa: E402
import royalesim  # noqa: E402

PAIRS = [
    ((["ArcherQueen", "Knight", "Archer", "Musketeer", "Giant", "Fireball", "Arrows", "Ghost"], [0, 1, 0, 2, 0, 0, 0, 0]),
     (["GoldenKnight", "Miner", "Knight", "Musketeer", "IceWizard", "Log", "Zap", "Poison"], [0, 0, 1, 0, 2, 0, 0, 0])),
    ((["Monk", "SkeletonArmy", "Witch", "Rocket", "Tombstone", "GoblinBarrel", "Tornado", "Valkyrie"], [0, 1, 0, 0, 0, 0, 0, 2]),
     (["MightyMiner", "Graveyard", "Freeze", "Bats", "IceSpirits", "Mirror", "Wizard", "Earthquake"], [0, 0, 0, 1, 1, 0, 2, 0])),
]


def main():
    out = open(sys.argv[1], "w")
    out.write(json.dumps({"meta": {"ENTITY_FIELDS": royalesim.ENTITY_FIELDS, "SPELL_FIELDS": royalesim.SPELL_FIELDS,
                                   "STATUS_BITS": royalesim.STATUS_BITS, "SUB": royalesim.SUBTILE_PER_MILLITILE,
                                   "version": royalesim.__version__}}) + "\n")
    for p, (d0, d1) in enumerate(PAIRS):
        b = rl_env.Battle(1000 + p, deck0=d0[0], deck1=d1[0], forms0=d0[1], forms1=d1[1], level=11)
        rng = random.Random(p)
        out.write(json.dumps({"pair": p, "names": b.names, "decks": b.decks, "forms": b.forms}) + "\n")
        while not b.done and b.tick < 2400:
            st = b.state
            acts = {}
            if b.tick % 20 == 0:
                for team in (0, 1):
                    pl = st["players"][team]
                    if pl["pending"]:
                        continue
                    ab = [k for k, r in enumerate(pl["abilities"]) if r[0] and r[2] * 1000 <= pl["elixir_milli"]]
                    if ab and rng.random() < 0.7:
                        acts[team] = (4 + ab[0], 0, 0); continue
                    ok = [k for k in range(min(4, len(pl["hand_costs"]))) if pl["hand_costs"][k] * 1000 <= pl["elixir_milli"]]
                    if ok and rng.random() < 0.6:
                        k = rng.choice(ok)
                        acts[team] = (k, rng.randrange(18), rng.randrange(15))
            rec = {"pair": p, "tick": b.tick, "acts": {str(k): v for k, v in acts.items()}, "state": json.loads(b.b.state_json()),
                   "history": b.history[-8:]}
            out.write(json.dumps(rec) + "\n")
            b.step(acts); b.take_reward(0); b.take_reward(1)
        out.write(json.dumps({"pair": p, "end": {"tick": b.tick, "winner": b.winner}}) + "\n")
        print("pair", p, b.tick, b.winner, flush=True)
    out.close()


if __name__ == "__main__":
    main()
