# FirstLight General (adapted) on crforge

Board label: **FirstLight General (adapted)**.

## What runs

| Piece | Source |
|---|---|
| Model | FirstLight CR's General checkpoint (Apache-2.0), as FL-Royale exports it for 16.635: `onnx_v2/v4_general16635forms_fullshape_uint8_embedded.onnx`, sha256 `1e0464cf…`. These are General's weights. Only the card vocabulary is migrated to the 16.635 forms; the model was not fine-tuned. |
| Tensorizer and decoder | FirstLight's V4 `native_runner.training.v4` through FL-Royale's numpy port (`server16635/mobile-semantics`; same logic, numpy in place of torch) |
| Adapter | `fl_crforge/` (this folder) |

The adapter reads only the seat's crforge observation (schema v4, int32 `[7024]`) and its mask (`[2307]`). crforge already writes the fair view there. The adapter reads no field-export block and no other seat. It adds no game logic and no look-ahead.

## Entry point for the runner

```python
from fl_crforge.bot import FirstLightBot          # needs FL_BUNDLE (or FL_HOME) and crforge_env importable
bot = FirstLightBot(vector, seat, decks, slots, episode_id="game-17", threads=1, model_name="general")
action = bot.act(vector.observations[i, seat], vector.masks[i, seat])   # every decision, from tick 0
```

- `decks` and `slots` are per side: the 8 card row names and the slot flags given to `VectorBattle.reset`.
- Make one bot per seat per game. It keeps the LSTM state and the tensorizer history.
- `model_name` takes `"general"`, `"il"` or `"active_il"` (FirstLight main's three V4 checkpoints, 16.635 exports), or comes from the env var `FL_MODEL`.
- Threads: ONNX Runtime uses one intra-op thread.
- `fl_crforge/harness.py` (`make_vector`, `play`) is a full game loop example.
- Set-up: a venv with numpy, jpype1, onnxruntime, gymnasium and pettingzoo.

## Loop (`bot.py`)

1. Every crforge decision (5 ticks), the `SeatTranslator` turns the seat's observation into the ObservationV1 that FirstLight's native engine produces.
2. The tensorizer turns that into the 89 V4 tensors, and the ONNX model runs with its LSTM state.
3. The output is decoded deterministically. There are no forced plays: those are FL-Royale server rules, not FirstLight's.
4. As in FirstLight's `evaluate.py`, the model is first asked at tick 90. Earlier frames are only tensorized, so the history builds up.
5. The first play or ability of the decoded sequence becomes one crforge action:
   - a troop or spell plays the cell's tile;
   - an even-footprint building (only the Tesla is 2×2) plays the tile whose landing corner is V4's corner (cell + 0.5).
6. Faults never silence the bot. If one frame fails to tensorize or decode, the bot retries that frame with its own champion abilities removed; if that also fails it waits for that one decision only. Counters: `stats["errors"]`, `ability_fallback`, `waited_on_error`, `last_error`.

## Field map (crforge → ObservationV1)

**Frames**
- seat 0: `x = 18000 − x'`, `y = y'`
- seat 1: `x = x'`, `y = 32000 − y'`
- Tiles map the same way.
- The header's left and right towers are as the seat sees them, so seat 0's left is the absolute right.

**Ids**
- Towers are 0–5 (`3·owner + {king, left, right}`), matched by position.
- Every other entity is `1e9 + seat id`.

**Towers**
- Hit points come from the header. Target, buffs and timers come from the tower's row.
- The idle target is native's constant table.

**Units**

| ObservationV1 field | From crforge |
|---|---|
| `native_data_global_id` | the row's global id (`data/idmaps.json`, built by `tools/build_idmaps.py` from crforge's tables and FL-Royale's id registry) |
| `card_id` | the card that summons the row. Evolved and hero rows carry their form card (13xxxxxx / 203xxxxxx). |
| `entity_kind` | native's rule (the card's kind; "unknown" for form cards) |
| `velocity` | `dx, dy / 5` (none on first sight) |
| `attack_state` | native's `resolve_attack_runtime` rule on `load_ms` / `attack_ms` |
| deployment | `deploy_ms` |
| visibility | the hidden and invisible flags |
| effects | the `buff_*` slots (crforge buff names → native buff ids) |
| `evolution_state` | EVOLVED for 13xxxxxx rows |

**Projectiles and area effects**
- Projectiles carry the row's gid, the aim, and the source (see the fills below).
- Area effects carry the row's gid and the card that casts them.

**Actor**
- Elixir, hand (`hand_card`), next card, deck and cycle (`queue`, then the cards still in flight).
- Forms come from `hand_form`.
- Evolution states come from `deck_evolution` and the slot flags.
- Champion abilities come from the champion rows: phase from the button state (native's table), cooldown, charges, and `available` from the mask.

**Enemy**
- Revealed cards come from `enemy_play_*` rows once the card is shown.
- `action_executed` events carry the cast row's form and the shown point. The tracker uses them to count the enemy's cycle and elixir.
- An `ability_activation` event fires when an enemy champion's `ability_ticks` falls inside the window.

**Events**
- spawn and death
- damage, from a hit-point drop where both readings are known
- tower damage and destroyed
- target acquire, change and lose
- effect apply and remove
- own and enemy card executions
- ability activations

**Mask**
- The crforge mask under rule 2 (landing tiles) becomes the absolute 32×18 grid per hand slot.
- Buildings get native's footprint and subcell offset. Ability sources come from the open ability actions.

**Decks**
- Both decks and their slot flags go to the tensorizer's episode config, because the ladder makes decks public.
- The enemy's hand, cycle and elixir never do. The tracker derives them only from shown plays.

## Inputs filled neutrally (possible handicaps)

| Input | crforge shows | Fill |
|---|---|---|
| Enemy hit points and shield with no health bar drawn (e.g. an unhurt Dark Prince or Guards) | −1 | `max_hp` and the row's full shield: exact while the unit is unhurt, which is when the bar is hidden |
| Enemy unit underground (Miner, Goblin Drill trail) | a trail naming no row | left out until it surfaces (FirstLight's native view shows it, so the bot learns it later than native) |
| Projectile source entity and card | none | the king tower for a spell; otherwise the nearest friendly unit, or the nearest friendly tower if closer |
| Card of spawned sub-units (Witch's skeletons and similar) | the row | the card whose `SummonCharacter` is the row. Its causal group is a `spawn_wave`, not a deployment. |
| Attack windup, release and backswing phases | timers only | "unknown", as native reports when it has no hook edge |
| Capture, relocation and periodic runtimes, resource states | none | empty (native leaves them mostly empty too) |
| Enemy launched spell's aim before it lands | −1 | no target position |

| Spawned units' card and group (a Witch's skeletons) | the row | the nearest friendly unit of another row within 3.5 tiles, seen last frame or this one; only for a row whose card is not in that side's deck |
| Hand slot order | crforge's slot order | kept. It differs from FirstLight's native hand order for the same battle (an engine difference). The model sees the slot as an id. |
| Hand legality before the start cooldown (ticks 0–5) | crforge closes every slot | kept. The model is first asked at tick 90. |
| Own champion ability whose unit cannot be bound to exactly one deck card (FirstLight's rule; seen with the Ice Wizard hero, 22 of 200 pool decks) | the champion row | the unit is filed under the ability's card when that card is in the deck (`ability_source_rebound`); otherwise the ability is shown unavailable with no source (`ability_unbound`) |
| Mirror in hand | the Mirror card and crforge's cost | the slot repeats this seat's last played card at its cost + 1, and its placement mask is filed under that card, as native files it (FirstLight refuses a Mirror mask filed under Mirror). Before any card has been played, Mirror is shown unplayable (`mirror_closed_unresolved`). Only pool deck 197 has Mirror. |
| Placement mask | rule 2: landing tiles only | kept. It is a strict subset of native's (paired: about 5% of native-open cells closed, none extra). |

## Settings that differ from how General was trained (handicaps)

- **20-tick play delay.** General (main branch) trained without it. crforge runs every play 20 ticks after it is given.
- **One action per decision.** The decoded sequence's second micro-action is dropped (counted as `dropped_second`). Its `delay_offset_bin` is ignored, because crforge has no sub-decision timing.
- **Mask rule 2.** Only tiles where a card lands unmoved are open, so V4 cells outside them are closed.
- **The engine.** crforge is a reimplementation of the battle core (16.635.8 data), not the native engine General trained in.
- **The model.** It is the 16.635 vocabulary migration of General, not a 16.635 fine-tune.

## Tests (`tests/`, run on the evaluation cluster)

- `paired_native.py` (field parity, test 1, and tensor parity): FL-Royale route-B runs are native battles with seat 0's native FAIR ObservationV1 dumped at ten ticks, plus the same battle as a crforge replay. crforge labels the replay, the adapter translates seat 0, and the two sides are compared field by field and tensor by tensor (each side through a fresh tensorizer).
- `live_checks.py`:
  - action round trip: where a V4 play lands, for both seats and for troops and a 2×2 building;
  - hidden information: seat 0's adapter output with the enemy giving a play matches the output with the enemy waiting, until the play runs;
  - a Royal Ghost and an Archer Queen stay listed;
  - an enemy champion ability shows as an activation;
  - determinism.
- `smoke_games.py`: General vs ScriptedBot on both sides, and General vs itself, on season decks at level 11.

## Other FirstLight models

- **IL and Active IL** (main branch): same architecture, inputs and decoder. FL-Royale exported both for 16.635, so they run here with `model_name="il"` or `"active_il"`. Both were smoke-tested and won both sides against ScriptedBot.
- **Everlight** (`yes-delay` branch): runs, see "Everlight" below.

## Everlight (`fl_everlight/`)

Board label: **FirstLight Everlight (adapted)**.

| Piece | Source |
|---|---|
| Model | `checkpoints/Everlight/v15-general-il100-kl5e-2-v80.pt` on FirstLight_CR `yes-delay` (sha256 `39e3a6e9…`), catalogs migrated to 16.635 by `tools/migrate_everlight.py`: `everlight16635.pt`, sha256 `d906e131…`. Weights unchanged (the row remap is FL-Royale's `migrate()`, same new/dropped rows as General's migration: 1 card, 2 abilities, 30 archetypes, 12 effects, mechanic vocabularies). |
| Runtime | `yes-delay`'s own V4 tensorizer, model and decoder in **PyTorch** (no ONNX export), staged by `tools/stage_everlight.py` as the package `native_runner_ev` with FL-Royale's cache16/forms16 rewrites (16.635 pins, hero forms, ability vocabulary 32, archetype capacity 480) and its `competitive_v2` data. The renamed package lets it share a process with General's `native_runner`. |
| Translator | General's `fl_crforge.translate` (unchanged). |

Bundle (`EV_BUNDLE`): `native_runner_ev/`, `model/everlight16635.pt`, `source_manifest_everlight.json`.
Everlight has its own bundle and code folders; General's `code/` and `bundle/` are untouched.
The model's catalogs are identical (catalog ids) to the ones General's runtime tensorizer uses.

What differs from General's loop (`fl_everlight/bot.py`):
- **Own in-flight commands** (card runtime features 16–20): the seat's crforge `pending_*` rows become
  `pending_actions` (card, target cell as the bot chose it, else the row's landing tile; ticks left), and an
  ability slot with `ability_command_ticks > 0` becomes a pending ability. Feature 17 (ticks left) is zeroed by
  Everlight's own config (`neutralize_pending_ticks_remaining`).
- **Model:** architecture from the checkpoint contract (CNN 128×5, LSTM 768), strict load with the contract
  checked, `act` (deterministic), delay policy `earliest` and delay bins up to 200 ms as recorded in the
  checkpoint. Torch on CPU, 1 thread.
- **Fallbacks/handicaps:** near-miss slots (affordable only within the 0–4 tick touch window; Everlight's
  `delay_aware_legality`) are shown closed, because crforge's mask closes them; the decoded delay offset is
  dropped (play at the decision tick; `earliest` makes it 0 for affordable cards); second micro-action dropped;
  mask rule 2; crforge engine. Everlight was trained with the 20-tick delay that crforge applies.
- Tests: `tests/smoke_everlight.py` (Ice Wizard hero and Mirror decks vs ScriptedBot).

Results: kept on the evaluation cluster, not included.

## Hog 2.6 specialist 2 (`fl_hogspec/`)

Board label: **FirstLight Hog 2.6 specialist 2 (adapted)**, specialist entry `spec-fl-hog26-s2` on pool deck 3.

| Piece | Source |
|---|---|
| Model | `checkpoints/2_6hog_expert/hog26-specialist2.pt` on FirstLight_CR main (upstream commit `4c82496`; sha256 `dcd4f272…`, matches the repo's `checkpoints/manifest.json`). Checkpoint id `fb157f32…`, `ppo-league-snapshot`, update 616, 12.68 M parameters, gate temperature 0.2. |
| Migration | FL-Royale's own General route, re-run on the evaluation cluster: stock key dump (15.535.86 catalogs), then `migrate()` under `forms16` + `fl16` with the `ws16` workspace (`hogspec_tools/migrate_hogspec.py`). Output `hog26_s2_16635forms.pt`, sha256 `c3d387a3…`. Weights unchanged. |
| Export | FL-Royale's `export16_onnx.py` unchanged (through `hogspec_tools/export_safe.py`), torch 2.13.0+cpu, onnx 1.23.0, onnxscript 0.7.2, onnxruntime 1.30.0 (FL-Royale's versions). `model/hog26_s2.onnx`, sha256 `5627e48c…`, General's binding. |
| Runtime and translator | General's: `fl_crforge` (unchanged, from General's code dir and `FL_BUNDLE`). `fl_hogspec/bot.py` only registers the specialist's ONNX session in `fl_crforge.bot._MODEL` under `hog26_s2` and subclasses `FirstLightBot`; General's and Everlight's files and adapter hashes are untouched. |

Bundle (`HS_BUNDLE`): `model/hog26_s2.onnx`, `source_manifest_hogspec.json`
(source, migration report, export record, hashes of the FL-Royale files used). Code: `hogspec/code/fl_hogspec`.
The runner wrapper and roster entry belong to the ladder's own code and are not included.
Deck: `spec_deck.json`.

**Deck.** Evo Cannon, Evo Skeletons, Hero Musketeer, Hog Rider, Ice Golem, Ice Spirit, Fireball, The Log
(`docs/training_history.md` §5, `checkpoints/README.md`), Tower Princess, = pool deck 3 (order differs; crforge
shuffles decks, so it changes nothing). All cards and forms exist in crforge 16.635.8. The tower troop is not
recorded upstream (empty `extra`, no published deck pool); Tower Princess is FirstLight's default. PPO used
levels 11 and 16 (50/50); the board plays 11. Like General, it trained on main **without** the 20-tick delay.

**Decoding.** Since 9 Dec 2026 the board plays Everlight with `decoding="sample"` (`sample_for_ppo_rollout` at the
checkpoint's own PPO temperatures, torch reseeded from the seat's seed each decision), re-placed from zero. The
default, used before, is FirstLight's `evaluate.py` default (no `--sample`): the deterministic V4 decoder; first play of the
decoded sequence; first decision at tick 90. Same handicaps and neutral fills as General (above).

**Safety.** The `.pt` was inspected with `pickletools` first (globals: `collections.OrderedDict`,
`torch._utils._rebuild_tensor_v2`, `torch.FloatStorage`, `torch.ByteStorage` only), then loaded only with
`weights_only=True`; every `torch.load` in the migration and export processes is forced to `weights_only=True`.

### Checks (the evaluation cluster)

Results kept on the evaluation cluster, not included.

| Check | Result |
|---|---|
| Source hash | `dcd4f272…` = the repo's `checkpoints/manifest.json` |
| Safe load | pickletools: 4 globals, all tensor rebuild/storage types; `weights_only=True` load ok |
| Row keys (stock dump) | identical to FL-Royale's `General.keys.json` in all 12 groups (card 124, ability 25, arch 429, effect 172, 8 mechanic vocabularies) |
| Pipeline reproduction | General migrated here with the same code = FL-Royale's `General-16635-forms-init.pt` bit for bit (481/481 tensors, same contract); its ONNX re-export has the live `general.onnx`'s I/O, 7187-node op sequence, 387 initializers and constants (file bytes differ: names/metadata) |
| Specialist migration | same contract and catalog ids as General's 16.635 checkpoint; same report (461 copied; new rows: card 1, ability 2, arch 30, effect 12, …; dropped: arch 6, effect 3, …); 461/461 copied tensors equal the source, every remapped row is a source row or a new zero row (`verify_rows.py`); temperatures kept |
| Export | ORT parity ok (integer outputs equal, LSTM state diff ≤ 2.8e-7, forced path ok), General's binding |
| `paired_native` (field + tensor parity) | output byte-identical to General's `results/paired.json` (translator and tensorizer unchanged) |
| `live_checks` actions, hidden | actions 8/8 landed exactly; hidden: identical observations and tensors until the enemy play runs; Royal Ghost listed. Same as General |
| `tests/hogspec_checks.py` | loads with General's binding; deterministic (600 steps, same actions); vs a General shadow on the same frames 53 different plays, 6 same, 678 both wait; training-deck flag set |

**Smoke games** (`tests/smoke_hogspec.py` through `towerbench.runner.play`: 250 ms deadline, forfeits, records;
specialist on pool deck 3, opponent decks drawn from the pool, each pair on both seats; 10 pairs per opponent and
hardware; one worker process per opponent, each pinned to one core, JVM 1 processor, ONNX 1 thread). The
specialist always runs ONNX Runtime on its one CPU core; the GPU (V100) only serves Lily IL.

| Hardware | Opponent | Specialist wins | Errors | Illegal | Late (forfeited) | Latency mean / p95 (median game, worst game) / max ms |
|---|---|---|---|---|---|---|
| 1 core (Xeon Gold 6242) + 1 GPU | crforge-scripted | 20/20 | 0 | 0 | 4 of 15,708 | 76.5 / 80.3, 106.3 / 296.5 |
| 1 core (Xeon Gold 6242) + 1 GPU | Lily IL | 8/20 | 0 | 0 | 2 of 17,330 | 86.3 / 100.6, 117.3 / 250.9 |
| 1 core (Xeon Gold 6326), no GPU | crforge-scripted | 19/20 | 0 | 0 | 0 of 16,632 | 57.9 / 61.2, 73.8 / 172.0 |
| 1 core (Xeon Gold 6326), no GPU | Lily IL | 9/20 | 0 | 0 | 4 of 17,208 | 57.9 / 60.9, 67.2 / 373.5 |

No truncations or faults; no `off_mask`, `no_tile` or dropped second actions; 12-26 champion abilities per 20 games.
Latency is General's (same graph): the difference between rows is the node's CPU, not the GPU.

Scripts: `hogspec_tools/migrate_hogspec.py` (inspect, keys, migrate, compare, keyscmp), `export_safe.py`,
`verify_rows.py`, `onnx_compare.py` (the cluster job scripts that ran them, key dump and migration at 1 thread,
~20 s each, then export + bundle + pin, checks and smoke games, are not included). Venv for migration/export:
FL-Royale's versions + pytest for the exporter's tensorizer fixture.
