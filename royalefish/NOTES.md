# RoyaleFish B-general-12m-424k (adapted) on crforge

Manifest: `ADAPTER.toml`. All games and tests ran on the evaluation cluster (one pinned core per process).

## What runs

| Piece | Source |
|---|---|
| Model | RoyaleFish `models/B-general-12m-424k.pt` (sha256 `83d550fd…`), loaded as `rf_eval/play.py` loads it |
| Encoder | RoyaleFish's own `conversion/prepare_dataset.py encode()`; the adapter only builds the RoyaleSim-shaped state it reads |
| Runner parts | H, M, A, S, X, R as in `training/league.py` worker encode; sampling as `league_common._act` |
| Adapter | `rf_crforge.py` (state + decision), `static_tables.py` (table facts) |

## Mapping

- **Frame**: crforge's seat frame (own king at the bottom) is RoyaleFish's team-0 frame. Positions map by identity, in game units.
- **Actions**: card `c` at cell `row*18+col` → `1 + c*576 + cell`; ability button k → `2305 + k` (crforge slot order = RoyaleSim's: hero first, champion second).
- **Time**: RoyaleFish's `now` = crforge tick + 20 (its LAND). Enemy plays enter the history when the screen shows card and point, with give tick = run − 20.
- **Elixir**: crforge ten-thousandths // 10 = RoyaleSim milli. Rate = 28000 / `game.full_bar_ms`.
- **Cards**: crforge rows and RoyaleSim names agree. An entity's card comes from the table closure of the deck's cards (plain, evolved and hero rows). Rows the closure misses use fallbacks: name prefix, then the rows that name the unit, then the name stem. Examples: `Ghost_EV1_Summon_*`, `Graveyard_rework_Skeleton`, `IceWizardHero_IceCube`, `SpearGoblin_Dummy`, and FireSpirits from FirespiritHut. Shared units use the most recent play of a candidate card. The card is fixed per entity id at first sight.
- **Forms**: evolved and hero come from the row name or, for units crforge plays on the plain row, from the form of the latest play of that card by that side, fixed at first sight. In those cases the unit type maps to RoyaleSim's `<row>_EV1` or `<row>Hero` (and `electro_dragon_ev1`).
- **Spells**: only projectiles and areas of spell cards count. Projectiles of one card and side that land within 3 ticks of each other form one volley at their mean aim, the way RoyaleSim rows Arrows. An enemy launch's aim isn't shown, so its position is used, with delay = distance / observed speed.
- **Entities**: hp −1 (no bar drawn) becomes max_hp, per crforge's bar rule. Stun comes from stun or freeze buffs, towers included. Knockback is always 0 (no such field). `ability_active` is approximated as the first 60 ticks of `ability_ticks`.

## Hidden information

- The adapter reads seat and public fields only, plus 4 whitelisted fields: `enemy.ability.{champion,state,cooldown_ms,charges}.true`. The ladder rules make the enemy champion's charge public.
- These are reduced to RoyaleFish's two enemy button bits without the enemy's elixir. Available = ready, not-enough-elixir, casting or disabled, with no cooldown left. Active = pending, all charges used, or charges 0 while the champion lives.
- The enemy's elixir, hand, next card and evolution progress are blanked (0 or −1).
- Royal Ghost and other invisible units are kept with their flags, as the screen draws them.
- `run_games.py audit` scrambles every hidden field and the other seat's seat fields, swaps Ready↔NotEnoughElixir, and requires a bit-identical model input.

## Decision rules (RoyaleFish's own, declared)

- Decide every 10 ticks (500 ms), and only when `can_play` holds (nothing waiting and something affordable). Otherwise wait.
- X rule: the first card is forced at full elixir.
- RoyaleFish's masks A and R are ANDed with crforge's slot mask, and its cell mask with crforge's landing tiles (mask rule 2).

## Parity (tests/paired.py, RoyaleSim 0.1.55 vs crforge in lockstep)

- Exact: the clock, overtime, button cost and active, X, M age, entity first-sight flags, and most first-sight positions.
- Engine divergence, not mapping:
  - hand deal order (H, A, S);
  - elixir after plays, about 1.6 ticks behind RoyaleSim;
  - later positions and hit points;
  - tower fall timing.
- Fixed in 0.1.1 after the first run:
  - the rate scale;
  - card attribution of spawned units;
  - evolved forms and unit types;
  - same-tick history order (RoyaleSim puts game side 0 first);
  - Arrows volleys;
  - tower stun.
- Still open:
  - RoyaleSim lists some unit-card projectiles and areas as spells (Princess arrows, the Skeleton Balloon bomb, the Ghost evo summon area). The adapter doesn't.
  - Prince `charged` and tower or building `attacking` differ.
  - Unmapped row: `IceWizardHeroFloatingCube`, which has no RoyaleSim unit type.

## Results (v0.1.1, the evaluation cluster, 1 pinned core)

- **Paired** (4 games, 1928 seat-steps):
  - M is exact (card, form, mine, x, y, age).
  - The clock, rate, buttons, X and entity first-sight flags are exact.
  - No unknown cards.
  - E.count differs in 1224 of 13968 groups and G.elixir in 990 of 1928 steps. Both are engine divergence; see Parity.
- **Audit**: 3726 decisions over 3 games with hidden fields scrambled. The model input is bit-identical in all of them.
- **Determinism**: replaying the same seeded game gives the same actions (seed 9500).
- **Smoke**:
  - games: RF vs ScriptedBot (home and away, 2 deck pairs) and RF vs RF, at level 11 with the 20-tick delay;
  - 0 illegal actions, 0 errors, 0 faults, 0 aim mismatches;
  - run refusals: an occasional code 4, and ability code 1014 (1006 once);
  - RF beat ScriptedBot in 4 of 4.
- **Latency**: 17–33 ms per decision mean and 276 ms max, on one CPU core with torch 2.5.1 at 1 thread.

## Runner entry point

```python
import rf_crforge as RC
static = RC.Static(vector.vocabulary, vector.buff_names, tables_dir)   # once
model = RC.load_model()                                                # once (RF_HOME, RF_TABLE, RF_CKPT env)
bot = RC.RoyaleFishAdapter(static, model, seed=s, cell_mask="crforge") # per seat per game
view = Registry.from_metadata(vector.metadata["fields"]).view(vector.fields, bot.reads())
action = bot.act(view, seat, vector.masks[0, seat], 0, schema.first_ability)   # every crforge decision
```

Set `bot.view_ticks` to the runner's decision_ticks (default 5). Example: `run_games.py` (`Runner.play`).

## Which RoyaleFish model

This adapter runs **B-general-12m-424k**, the RLB model with its own loader and the RoyaleSim encoder. RoyaleFish warns that this model was trained with no effective command delay, and the ladder plays with 20 ticks. **B-general-v275** is a different family: a recurrent V4 actor-critic of about 17M parameters, loaded by `load_policy_v4` from the V4 framework, with the 16.635 card data in `data_16635/`. It reads V4 tensors, not this encoder, so it can't be a switch in this adapter. The path to run it would reuse `adapters/firstlight` (crforge → ObservationV1 → V4 tensorizer) with RoyaleFish's `data_16635` card tables, plus a torch `load_policy_v4` runner with the LSTM state in place of the ONNX model.

---

# RoyaleFish B-general-v275 (adapted) on crforge: `rf_v4/`

Added 2 Dec for TowerBench run 2. B-general-12m-424k above is untouched (`rf_crforge.py` and its runner wrapper).

| Piece | Source |
|---|---|
| Model | RoyaleFish `models/B-general-v275.pt` (sha256 `fd756235…`, checkpoint id `RoyaleFish-B-general-v275-16635`, PPO update 275, 16.87M parameters) |
| Framework | FirstLight CR `native_runner` at branch **yes-delay** (`d29716d`) + RoyaleFish `patches/native_runner_16635.diff` (applies cleanly) + RoyaleFish `data_16635` as `data/competitive`. Built as `royalefish/v4rt` (not included; see the top-level README.md). |
| Translator | `rf_v4/translate.py`, a verbatim copy of `adapters/firstlight/fl_crforge/translate.py` (sha256 `4c028b52…`, 2 Dec, with the Ice Wizard hero and Mirror fixes), plus `rf_v4/data/idmaps.json` (sha256 `0da63ec5…`) |
| Bot | `rf_v4/bot.py` (`RoyaleFishV4Bot`); the runner glue belongs to the ladder's own code |

## Why not the main-branch V4 path

v275 has the yes-delay (Everlight) architecture: LSTM 768, 5 spatial blocks of 128 channels, 21 card runtime features (16-20 = the actor's own pending command), `delay_aware_legality`, `neutralize_pending_ticks_remaining`. The main-branch loader (`rf_runtime2`) refuses its contract. The yes-delay `load_policy_v4` builds the model from the checkpoint's own `model_config`.

RoyaleFish's 16.635 catalogue is not FL-Royale's: the card list, archetypes and buffs are the same sets, but feature rows differ and RoyaleFish has no `ElectroWizardHero_Ability` (25 ability ids vs 26). So the model runs on RoyaleFish's own tensorizer and catalogue, not FL-Royale's numpy port.

## Decision rules (RoyaleFish's own)

- Asked every crforge decision (5 ticks) from the first frame, as RoyaleFish's ever_collector serves its B models.
- Sampled with `sample_for_ppo_rollout` at the checkpoint's own temperatures (gate 0.3, action 1, continue 1); delay policy `earliest` (from the checkpoint). Torch's generator is reseeded per seat and decision.
- First play or ability of the decoded sequence; the second micro-action and delay offset are dropped. A play off crforge's mask (rule 2) is a wait.
- `pending_actions` is filled (the translator leaves it empty): card plays from crforge's own pending rows, each matched to the slot and V4 cell this bot gave; abilities for 20 ticks after they are given. The ticks-remaining feature is neutralized by the model config anyway.

## Known handicaps

- Delay-aware legality: v275 learned that a slot becoming affordable inside the decision window is legal. crforge's mask only opens affordable slots, so such plays become waits.
- Everything listed for FirstLight General's translator (neutral fills, mask rule 2, 20-tick delay, crforge engine).

## Run 2 (2 Dec, `eval/results/run2/royalefish-v275`, 500 games, the evaluation cluster, CPU only, 1 core per worker)

- 0 faults, 0 bot errors, 0 truncated; 1 illegal action (a Mirror play crforge refused as NOT_MODELLED, pool deck 197).
- Fallbacks: 92 seat-games had an Electro Wizard hero slot given to the tensorizer as plain (RoyaleFish's catalogue has no `ElectroWizardHero_Ability`); in 46 games the own E-Wiz hero ability made the first try fail every decision (5167 times) and the retry without own abilities succeeded (no waits).
- About 216 ms per decision on one core (model forward dominates; the translator is about 1 ms).
- Record: 100-0 ScriptedBot, 78-22 FirstLight General, 76-24 Lily IL, 61-39 Lily PPO, 70-30 B-general-12m.

---

# RoyaleFish specialists (spec board): `rf_spec.py`

Added 5 Dec. Each entry is one RoyaleFish model with its one deck. The generalist entries are unchanged: `rf_crforge.py`, `rf_v4/` and their runner wrappers were not edited, so their recorded adapter hashes stay the same.

| Entry | Model (RoyaleFish 706c5c9, Apache-2.0) | sha256 | Family / path | Deck |
|---|---|---|---|---|
| `spec-rf-hog26-v1881` | `models/A-hog26-v1881.pt`, `RoyaleFish-A-hog26-v1881-ghost-16635`, update 1881, stage `ppo-ghost-group` | `3f1ddb5d…eb94bc` | V4 yes-delay, 17.5M. Its contract is identical to v275's (diffed field by field; same 497 tensors and shapes). `rf_spec.SpecV4Bot` is the `rf_v4` bot with this checkpoint. | pool 3: Evo Cannon, Evo Skeletons, Hero Musketeer, Hog Rider, Ice Golem, Ice Spirit, Fireball, The Log; Tower Princess |
| `spec-rf-mgiant-v3634` | `models/H-minion-giant-28-lightning-v3634.pt` | `3051f84c…72e30e7` | 12.67M RLB. Same keys, shapes, dtype and tau (0.3439) as 424k. `rf_spec.SpecAdapter12m` is the `rf_crforge` adapter. | pool 9: Evo Bats, Evo Cannon, Hero Ice Wizard, Barbarian Barrel, Knight, Lightning, Minion Giant, Skeletons; Tower Princess |

Files:
- `rf_spec.py`: loaders with pinned hashes, the two bot classes, and the deck guard.
- `spec_decks.json`: decks and their provenance.
- `spec_smoke.py`: smoke games through `towerbench.runner.play`.
- `spec_checks.py`: audit, determinism and LAND probe for the 12m entry.
- The roster entries, cluster jobs and runner glue (`make12m`, `makev4`) belong to the ladder's own code and are not included.

## Decks
- **Hog:** RoyaleFish's `config.HOG26_DECK_ID` (`523b6428…`) is the deck model A plays. It is a V4 content hash of RoyaleAPI keys plus the tower. Recomputed, exactly one candidate matches: `cannon-ev1, fireball, hog-rider, ice-golem, ice-spirit, musketeer-hero, skeletons-ev1, the-log` with `tower-princess`.
- **Minion Giant:** the deck comes from the README and from `training/README.md`'s `A_DECK` (the Fireball sibling, forms `[1,1,2,0,…]`) with Lightning in place of Fireball. `league_decks_web.json` holds this exact deck with the same forms. RoyaleFish never sets a tower troop, so the towers are RoyaleSim's Princess towers.
- Both decks are in the pool, and every card and form exists in crforge 16.635.8.
- A specialist seated with any other deck raises in `begin` (`rf_spec.check_deck`).

## Load safety
- `pickletools` was run on `data.pkl` before loading. The only globals are `collections.OrderedDict`, `torch._utils._rebuild_tensor_v2` and (12m only) `torch.FloatStorage`.
- Both checkpoints are loaded with `torch.load(weights_only=True)`. The V4 path loads through `read_actor_critic_checkpoint`.
- Both files are the git blobs at upstream HEAD 706c5c9 (`git hash-object` = `ls-tree`). They were not changed.

## Decision rules and delay (RoyaleFish's own, declared)
- **Hog v1881:** asked every 5-tick decision. It is sampled the way RoyaleFish's `ever_server` plays it (`load_policy_v4` + `sample_for_ppo_rollout`) at the checkpoint's own temperatures: gate **0.2**, action **0.5**, continue 1.0 (v275 uses 0.3/1/1). The delay policy is `sample`, because the checkpoint records none; it only picks the delay bin, which the adapter drops. It was trained in the same yes-delay framework as v275 (collector `simulated_card_delay_jitter_ticks = 3`), so the ladder's 20-tick delay matches as it does for v275.
- **Minion Giant v3634:** decides every 10 ticks under `can_play` with the X rule, as for 424k. The model was trained with a **real 1.5 s command delay (30 ticks)** on both sides; the ladder's delay is 20 ticks, which only affects when its own cards land. RoyaleFish's encoder uses one constant, `LAND = rl_env.COMMAND_DELAY`, in three places: the clock is tick + LAND, an enemy play enters the history LAND ticks after it was given (at landing), and history ages count from there. The entry runs the unchanged adapter with **LAND = 30** (`land` arg), so a given crforge state is encoded as training encoded it (an enemy row is first seen at age 30, the clock is offset by 30). **Inferred:** the v3634 training code is not public (HEAD still has `COMMAND_DELAY = 20` and the reset-order bug), so 30 rests on the README's "1.5 s" and on 50 ms ticks. Set `land: 20` to use the 424k convention instead.
- **GPU:** the 12m path runs on the CPU, like the live 424k entry, so on 1 core + 1 GPU the GPU is unused and the latency is the 1-core latency.

## Checks (the evaluation cluster, 5 Dec; outputs not included)
- **Inputs:**
  - **Hog:** the translator and tensorizer are v275's, unchanged, so the v275 notes apply. Its own deck reaches the tensorizer whole (`hero_form_dropped` 0 for its seat, Hero Musketeer abilities used). The 6 drops counted in the smoke games are opponents' E-Wiz hero (the known v275 fallback).
  - **Minion Giant:** the encoder is 424k's, so the 424k parity applies.
  - **Hidden-information audit** (`spec_checks.py audit`): 738 decisions in 2 games on its deck, both seats, hidden fields scrambled. The model input is bit-identical in every decision, and no cards are unknown.
  - **Unmapped row:** only `IceWizardHeroFloatingCube`, its own hero's cube, already listed as open for 424k. RoyaleSim has no unit type for it.
  - **Determinism:** the same seed twice gives the same 46 actions.
  - **LAND probe:** the clock input is tick + 30, and an enemy play is first seen at age 35 ticks (30, plus up to one 5-tick view before the next 10-tick decision).
- **Smoke games:** `towerbench.runner.play`, ladder rules, 250 ms deadline enforced, the specialist always on its deck, opponent decks drawn uniformly from the pool, 10 matchups x both seats.

| Entry | vs | Hardware (1 pinned core) | W-D-L | faults / trunc. | illegal | bot errors | late | ms mean / p95 (median game, worst game) / max |
|---|---|---|---|---|---|---|---|---|
| hog26-v1881 | ScriptedBot | + A40 GPU | 19-0-1 | 0 / 0 | 0 | 0 | 0 of 16,657 | 34.9 / 36.8, 61.4 / 157 |
| hog26-v1881 | Lily IL | + V100 GPU | 11-0-9 | 0 / 0 | 0 | 0 | 0 | 38.4 / 40.5, 76.4 / 181 |
| hog26-v1881 | ScriptedBot (4 games) | CPU only, Xeon 6326 | 4-0-0 | 0 / 0 | 0 | 0 | 23 of 3,911 (0.6%) | 152.5 / 159.7, 166.1 / 432 |
| mgiant-v3634 | ScriptedBot | CPU only, Xeon 6242 | 19-0-1 | 0 / 0 | 0 | 0 | 0 | 7.2 / 22.2, 29.1 / 147 |
| mgiant-v3634 | Lily IL | CPU only, Xeon 6242 | 12-1-7 | 0 / 0 | 0 | 0 | 0 | 6.6 / 20.0, 32.4 / 69 |

- **Hog on 1 core alone:** it fits the deadline but misses about 0.6% of decisions (spikes up to 432 ms). That is under the 5% listing limit but not zero. This was measured under the earlier 250 ms rule; since 9 Dec 2026 the board is CPU only with a 2,200 ms deadline on the reference core, far above these times.
- **Minion Giant:** its latency is per 5-tick call; its own 10-tick rhythm answers half the calls with an instant wait.
- **Engine refusals seen (hog):** START_COOLDOWN, and ability run codes 1006 and 1014. These are the same kinds as the generalist entries.
