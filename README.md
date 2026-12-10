# TowerBench adapters

Adapters that let open bots for the Clash Royale simulator crforge play on
[TowerBench](https://ofthevalley.cc/towerbench/) through their own observation encoding.

Each adapter reads one seat's crforge observation and legal-action mask, builds the input the bot's own
encoder expects, runs the bot's own model and decoder, and turns its choice into one crforge action. Adapters
only translate. They never add logic, look-ahead or forced plays, and they never patch a bot's gaps: an input
the bot cannot represent is passed through as the bot's own code represents it, or left unknown.

This repository holds adapter code, test scripts and result summaries only. No model weights and no upstream
code are included; each adapter loads them from a local checkout of the bot's own repository.

Every adapter folder has a `NOTES.md` with the field mapping, the hidden-information audit, the decision rate,
the checks and their results. `buttercup/`, `crrl/` and `royalefish/` also have an `ADAPTER.toml` manifest.

## Common requirements

- crforge ([github.com/voonhous/crforge](https://github.com/voonhous/crforge)), built, with its Python package
  importable and its 16.635.8 tables. The scripts take the install and table folders from `--install` /
  `--tables` arguments or from `CRF_INSTALL` / `CRF_TABLES`.
- The TowerBench runner package (`towerbench`) and its deck pool for the scripts that play ladder games.
- Ladder settings: decisions every 5 ticks, level 11, crforge's 20-tick play delay, mask rule 2 (landing tiles).
- Decision deadline: since 9 Dec 2026 the board is CPU only, one core per bot seat and 2,200 ms per decision on the
  reference core, scaled by CPU speed ([towerbench-eval](https://github.com/ofthevalley/towerbench-eval), README, Rules). Timings
  in the notes from before that date were taken under the earlier rule (one GPU per seat, 250 ms).

## buttercup

**Buttercup by B)**

The board's Buttercup entries (since 7 Dec 2026) run **the author's own crforge adapter**, `buttercup_crforge.py`
(`buttercup_crforge:make_bot`) at upstream commit `28427bf50fe9c321efa440de50410b681a4baa5b` (sha256 `9fb1219f…`),
with its default settings (play gate 0.45, leak guard 5 s, board advance 850 ms): the bare model, without the author's
live search. It is not in this repository; take it from the upstream repository. The adapter below (`bc_crforge.py`)
is TowerBench's own, written before the author's was published; it played the first Buttercup entries (up to run 14),
which the author's adapter replaced from run 15. It stays here as a reference and for its checks.

| | |
|---|---|
| Model | Buttercup e8 (`buttercup-e8.pt`), generalist |
| Upstream | [huggingface.co/beeahk/buttercup-clash-royale-ai-model](https://huggingface.co/beeahk/buttercup-clash-royale-ai-model), commit `9f10574dbd96820d0ca9d1f86f1f77ccff410122` |
| Licence | Buttercup Attribution License (the credit "Buttercup by B)" must be shown wherever the bot is listed) |
| Checkpoint sha256 | `59d9221f90a27f2e9ba860c8e954569c8e239b1f844aafd80478416a292de770` |
| Deck | any (generalist entry) |

Run:

- Download the upstream repository into `buttercup/upstream/` or set `BUTTERCUP_HOME`. The adapter calls the
  author's `live_bot` encoder and loads the checkpoint with `torch.load(weights_only=True)`.
- Roster factory `bc_bot:make` (args `interval_ticks`, default 10; `threads`; `frame`; `aliases`).
- Games: `python -I buttercup/run_games.py --interval 10 --opponent crforge-scripted --matchups 6 --out out/games.jsonl`.
  Paths come from `TOWERBENCH_ROOT` (the folder holding `RoyaleLadder/` and `crforge_eval/`), `CRF_INSTALL` and `CRF_TABLES`.
- Checks: `python -I buttercup/tests/checks.py {roundtrip,audit,symmetry} --out out/x.json`.

## royalefish

| | |
|---|---|
| Upstream | [github.com/fabiospalla9-tech/RoyaleFish](https://github.com/fabiospalla9-tech/RoyaleFish), commit `706c5c9acfdba50dd901a8d21014f8eba8b9d96d` |
| Licence | Apache-2.0 |

| Entry | Checkpoint | sha256 | Deck |
|---|---|---|---|
| B-general-12m-424k (generalist) | `models/B-general-12m-424k.pt` | `83d550fdcf6aae2d08f0da4bfc93245a79120d69878e7ee55d997fa6159bb220` | any |
| B-general-v275 (generalist) | `models/B-general-v275.pt` | `fd756235ec2583f67672efd299091392713fbac4d506c6f3c8d5be6f55af781c` | any |
| `spec-rf-hog26-v1881` (specialist) | `models/A-hog26-v1881.pt` | `3f1ddb5d1947a1d290f8cf418e0d6a38daa9bc1f8d669d529ed17f1d9eeb94bc` | Evo Cannon, Evo Skeletons, Hero Musketeer, Hog Rider, Ice Golem, Ice Spirit, Fireball, The Log; Tower Princess |
| `spec-rf-mgiant-v3634` (specialist) | `models/H-minion-giant-28-lightning-v3634.pt` | `3051f84c9159094472ede45688b642f1222be2c8c6855e1694d2475ec72e30e7` | Evo Bats, Evo Cannon, Hero Ice Wizard, Barbarian Barrel, Knight, Lightning, Minion Giant, Skeletons; Tower Princess |

Specialist decks with their provenance: `royalefish/spec_decks.json`. A specialist seated with any other deck
raises (`rf_spec.check_deck`).

Run:

- Clone RoyaleFish at the commit above into `royalefish/upstream/` or set `RF_HOME`. `RF_TABLE` defaults to
  `client160635007_20261103`; `RF_CKPT` overrides the 12m checkpoint; `RF_THREADS` defaults to 1.
- B-general-12m and the Minion Giant specialist: `rf_crforge.py` (`Static`, `load_model`, `RoyaleFishAdapter`),
  with RoyaleFish's own encoder. Example loop: `run_games.py` (`python royalefish/run_games.py smoke --install ... --tables ... --out out.json`).
- B-general-v275 and the Hog specialist: `rf_v4/` and `rf_spec.py`, on RoyaleFish's V4 framework. Build it
  into `royalefish/v4rt/` (or set `RF_V4_RUNTIME`):
  1. take `native_runner` from [FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) at branch
     `yes-delay`, commit `d29716d57ee32a9d39ff92bf513aea1b0f3f1d23`;
  2. apply RoyaleFish's `patches/native_runner_16635.diff` with `patch -p1`;
  3. copy RoyaleFish's `data_16635/*` into `native_runner/data/competitive/`;
  4. rename the package to `rf_native_runner` and replace the word `native_runner` with `rf_native_runner` in
     its `.py` files.
  `RF_V4_CKPT` overrides the v275 checkpoint.
- Specialist smoke games and checks: `spec_smoke.py`, `spec_checks.py`.

## firstlight

| | |
|---|---|
| Upstream | [github.com/Jaasssoooonnnnn/FirstLight_CR](https://github.com/Jaasssoooonnnnn/FirstLight_CR) |
| Licence | Apache-2.0 |

The models run on 16.635 versions of FirstLight's checkpoints: only the card vocabulary is migrated, weights
unchanged (NOTES.md).

| Entry | Source | sha256 of the file the adapter loads | Deck |
|---|---|---|---|
| FirstLight General (generalist) | main, General, ONNX export of the 16.635 migration | `1e0464cfc8f78776e1f480bc9535d266d4e7f34b7e5bc277f775a8d7fe9d9a53` | any |
| FirstLight IL (generalist) | main, IL, same route | `4b494a190e4930ecfe16434e45b1931e612532f0d0b1fffd0e42649767f3c491` | any |
| FirstLight Active IL (generalist) | main, Active IL, same route | `062d28b5cb5d924caccf78a39b8ba8bdfa201bd681c516b5b7fb51f0fa97ac15` | any |
| FirstLight Everlight (generalist) | `yes-delay`, `checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt` (sha256 `39e3a6e9929227aea0ad9841c5aa050ac10fa0061b8aa969708331a0f73adf12`), migrated; on the board with `decoding="sample"` (see Run) | `d906e131288f810b6409f6760b4b080dc66ba3ce42829ce89fe96db9d9e70965` | any |
| `spec-fl-hog26-s2` (specialist) | main `4c82496`, `checkpoints/2_6hog_expert/hog26-specialist2.pt` (sha256 `dcd4f272f7c2277c32a6008a489d2995bf4d507a80053ac04140673d43976186`), migrated (`c3d387a32d870646e50ffdb48d497264757b03321d5ee2fed2f7abb404c2d809`) and exported | `5627e48c403aa5405370cf74721e3ea8aeb7b1b97a860269abf92f0caa9a0a01` | Evo Cannon, Evo Skeletons, Hero Musketeer, Hog Rider, Ice Golem, Ice Spirit, Fireball, The Log; Tower Princess (`firstlight/spec_deck.json`) |

Run:

- General, IL, Active IL: `fl_crforge.bot.FirstLightBot(vector, seat, decks, slots, model_name=...)`. `FL_BUNDLE`
  points at the bundle laid out in `fl_crforge/runtime.py` (the numpy tensorizer and decoder, the 16.635 card
  package and the ONNX models); `FL_MODEL` picks the model. Example loop: `fl_crforge/harness.py`.
- Everlight: `fl_everlight.bot.EverlightBot`, bundle in `EV_BUNDLE` (made by `tools/stage_everlight.py` and
  `tools/migrate_everlight.py`), plus `FL_BUNDLE` for the shared translator. `decoding="argmax"` (default) is the
  model's deterministic act, FirstLight's evaluation default; `decoding="sample"` samples at the checkpoint's own PPO
  temperatures, as the model was trained, with torch reseeded from `seed` every decision. Since 9 Dec 2026 the board
  plays Everlight and Light Probe sampled (both re-placed from zero as new entries).
- Hog specialist: `fl_hogspec/`, bundle in `HS_BUNDLE` (made by `hogspec_tools/`), plus `FL_BUNDLE`.
- Tests: `tests/` (`paired_native.py`, `live_checks.py`, `smoke_games.py`, `smoke_everlight.py`, `smoke_hogspec.py`,
  `hogspec_checks.py`); they take crforge's install and tables from arguments or `CRF_INSTALL` / `CRF_TABLES`.

## crrl

| | |
|---|---|
| Model | cr-rl-public PPO, `ppo_step724051358.pt` (release `weights-2026-10-31`), specialist `spec-crrl-graveyard` |
| Upstream | [github.com/Superbaaaaber/cr-rl-public](https://github.com/Superbaaaaber/cr-rl-public), commit `1e48faccf10f1465d4a88dd018959aafec7eeb0a` |
| Licence | MIT (code and weights) |
| Checkpoint sha256 | `eb93bd3b44cefc18a059682aff80e82b435087bab05e46120e83e60eed90fef5` |
| Deck | Evo Baby Dragon, Evo Knight, Hero Tombstone, Ice Wizard, Graveyard, Poison, Tornado, Barbarian Barrel; Tower Princess (`crrl/spec_deck.json`) |

Run:

- Clone the upstream repository into `crrl/upstream/repo/` or set `CRRL_HOME`; put the checkpoint at
  `crrl/upstream/weights/ppo_step724051358.pt` or set `CRRL_CKPT`. The hash is checked at every load
  (`torch.load(weights_only=True)`).
- Roster factory `crrl_bot:make`.
- Games: `python crrl/run_games.py --opponent crforge-scripted --matchups 10 --out out/smoke.jsonl [--deadline]`.
  `LADDER` is the folder holding the ladder's `crforge/` and `eval/` folders (default: the folder holding this repository).
- Checks: `crrl/tests/checks.py`.

## clashformer

| | |
|---|---|
| Model | ClashFormer v4 (`v4_policy_best.pt` + `v4_gate_best.pt`), generalist, crforge-native |
| Upstream | [huggingface.co/azygod/clashformer-v2](https://huggingface.co/azygod/clashformer-v2), commit `13c7b62` |
| Licence | Apache-2.0 |
| Data version | trained on crforge game data 17.456.261209: give the roster entry `"vocabulary": "17.456.261209"` |

`clashformer_tb.py` only adds TowerBench's `Bot` base class to the author's `ClashFormerV4Bot`. The model reads card
and unit ids in 17.456.261209's numbering; in TowerBench's 16.635.8 battles the runner translates them by name
(see "Data versions" below). Without the translation it scores 6/24 against crforge's ScriptedBot, with it 22/24
(`clashformer/NOTES.md`).

## golemsmash

| | |
|---|---|
| Model | GolemSmash (`model.onnx`), generalist and Golem specialist |
| Upstream | [huggingface.co/willyy5/GolemSmash](https://huggingface.co/willyy5/GolemSmash), commit `f1fc2be` |
| Licence | MIT |

The author's `bot.py` is already a TowerBench bot on crforge 16.635.8: no adapter, only the roster entries
(`golemsmash/NOTES.md`).

## lightprobe

| | |
|---|---|
| Model | Light Probe v7 (`v7_upd_300.pt`), Graveyard specialist, a fine-tune of FirstLight Everlight |
| Upstream | [github.com/axiomgitt/Light-Probe-Clash-Royale](https://github.com/axiomgitt/Light-Probe-Clash-Royale), commit `217237d6`; weights on HF `axiomgitt/clash-royale-graveyard-ai` |
| Licence | MIT |
| Deck | Evo Furnace, Evo Knight, Ice Wizard hero, Barbarian Barrel, Goblin Hut, Graveyard, Poison, Skeletons (`lightprobe/deck11.json`) |

Same code as Everlight; runtime `firstlight/fl_lightprobe/` (Everlight's bot with the Light Probe weights,
migrated to 16.635 with `firstlight/tools/migrate_everlight.py`; `LP_MODEL` points at the migrated file).
The board plays it with `decoding="sample"`, as Everlight (entry `spec-lightprobe-v7-sample`).
Notes and the smoke script: `lightprobe/`.

## Data versions

crforge numbers cards and entities by sorting the row names of one game data version's tables, and the numbering
changes between versions (a row added or removed moves every later id). TowerBench's battles run on 16.635.8. A bot
trained on another data version declares it in its roster entry (`"vocabulary": "<data version>"`) and the
TowerBench runner translates every id of its observation by name ([towerbench-eval](https://github.com/ofthevalley/towerbench-eval),
`towerbench/vocab.py`, name lists in `pool/vocabularies/`). If your bot was trained on crforge main after
1 Dec 2026, it is probably on 17.456 data: say which version when you submit it.

## Licence

The adapter code in this repository is MIT (`LICENSE`). The models and upstream code keep their own licences
(`NOTICE`).
