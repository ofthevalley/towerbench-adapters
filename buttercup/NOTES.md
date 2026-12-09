# Buttercup e8 (adapted) on crforge

**Buttercup by B)**: the model's licence requires this credit to be shown wherever the bot is listed.

Manifest: `ADAPTER.toml`. Everything here ran on one workstation (5 Dec 2026), CPU only, at most two Python processes at once.

Bare model only. The author's live wrapper is not included: look-ahead search, Hog and Goblin Barrel reflexes, tower-finisher rules. The README says the model "was never tested without them".

## Files

| File | What it is |
|---|---|
| `bc_crforge.py` | The adapter: crforge seat view → Buttercup's own dictionaries → the author's tensorizer and network → crforge action |
| `bc_bot.py` | TowerBench bot (`PerSeatBot`). Roster factory `bc_bot:make`, args `interval_ticks` (default 10), `threads`, `frame`, `aliases` |
| `run_games.py` | Plays Buttercup against reference bots through the unmodified `towerbench.runner.play` |
| `tests/checks.py` | Spec §8.4 checks: `roundtrip`, `audit`, `symmetry` |
| `tools/human_replays.py` | Human-replay rates, orientation test, alias test (IL_Replay converted to crforge rows) |
| `tools/unit_coverage.py`, `tools/summarize.py` | Unit-name coverage; game summaries |
| `out/` | Results quoted below |
| `upstream/` | The download, git-ignored. HF repo `beeahk/buttercup-clash-royale-ai-model` at commit `9f10574d`. This differs from the analysed `93ca7dfa` in README.md only. |

## 1. Load safety

- **Download:** `buttercup-e8.pt` (130,436,449 bytes, sha256 `59d9221f…a292de770`) and the 24 text and code files went into `upstream/` only, pinned to the commit. All sizes match the HF tree.
- **Pickle, before loading:** `buttercup-e8/data.pkl` (21,424 bytes, 54 zip members, 48 storages) was disassembled with `pickletools`. Its only globals are:
  - `torch._utils._rebuild_tensor_v2`
  - `torch.FloatStorage`
  - `collections.OrderedDict`

  There is no other `GLOBAL`/`STACK_GLOBAL`, no `BUILD` and no `INST`/`OBJ`.
- **Load:** `torch.load(weights_only=True)` with no extra allowlist entries; all three globals are on torch's default list. `weights_only=False` was never used. The README's own snippet uses it; we don't.
- **Payload:** `schema`, `spec`, `model` (48 fp32 tensors, 32,601,131 parameters), `gate_actions` 3, `action_temperature` 1.0, `metadata`. No optimiser and no RNG state.
- **Spec:** width 2048, embed 48, encoder `pool`, layers 2, heads 4.
- **Metadata:** `live_deployment_allowed: False`, role `offline_v3_imitation`, `corpus_recipe: crforge v1`, `updates 314901`, EMA weights. Validation: gate accuracy 0.927, play recall **0.056**, play share 0.071, hand-card accuracy 0.678. The cadence fields are in §4.
- **Author's code:** read in full before use. It is plain torch and numpy modules.
  - No network, no subprocess, no `exec`/`eval`.
  - File reads: its own `generated/*.json`, plus the tensorizer's sha256 check of three of its own source files.
  - `pickle.loads(pickle.dumps(...))` appears once, as a deep copy of our own dictionaries.
  - **Flag:** `recurrent_policy_v2/v3.load_checkpoint` and `spatial_decision_policy.load_checkpoint` call `torch.load(weights_only=False)`, and three `save_checkpoint` functions write files. The adapter never calls any of them.
  - The code is imported from `upstream/` (appended to `sys.path`, the location checked), and every script runs under `python -I`.

## 2. Vocabulary and card coverage

- **535 entries:** `<pad>`, `<unknown>`, 204 `card:` (143 base, 43 `_EV1`, 18 `_hero`), 265 `unit:`, 64 `<spare:N>`.
- **Both questioned cards are present:** `card:BarbLog` and `card:MinionGiant`. The author's aliases do not follow from a missing vocabulary entry.
- **Which entries training touched.** Embedding-row norms separate trained from untrained rows. Spare (never used) rows average 0.84, at most 1.13.
  - `card:BarbLog` **2.40** is trained, as heavily as `card:Log` (2.58).
  - `card:MinionGiant` **0.85** is untrained. It is the only pool card that is.
  - Every `card:*_EV1` and `card:*_hero` row is untrained (about 0.7–1.0). Hands, decks and history use base card names, as `trained_form` and the format assume.
  - `unit:ChefTowerKing` 0.83 and `unit:DaggerDuchess` 0.85 are untrained. `unit:PrincessTower` 1.11 and `unit:KingTower` 1.36 are trained.
- **Pool:** all 120 base cards of the pool are in the vocabulary. Evo Giant and Evo Mirror have no `_EV1` row. That changes nothing, since the format never uses evolved card rows; the forms go through the deck's form field.
- **Units in human games:** over 300 IL_Replay battles (5.6 M entity rows), all 214 unit types seen reach the model by a known name. The four types its `trained_form` drops are removed: `IceWizardHeroFloatingCube`, `TombstoneHero_visual_dummy`, `IceWizardHero_IceCube`, `BalloonHero_Bomb`. One model unit, `BowlerHero_Siege`, has no crforge row.
- **Aliases applied as instructed:** `MODEL_CARD_ALIASES` (BarbLog → Log, MinionGiant → BabyDragon) on the own deck, hand, Next and own plays.
  - **Evidence against the BarbLog alias.** On 25 IL_Replay battles with Barbarian Barrel (119 human BarbLog plays), the model predicts the human's plays better without it:
    - card log-likelihood −0.55 without the alias against −0.83 with it;
    - tile log-likelihood −3.17 against −3.88;
    - overall tile log-likelihood −2.88 against −2.95 (`out/alias_on.json`, `out/alias_off.json`).
  - The checkpoint knows Barbarian Barrel. The alias looks like a leftover from an older model. **Ask the author.** `aliases=False` is available.
  - The MinionGiant alias matches the weights.
- **Tower troops:** as the author's `annotate_entities` does it. `DaggerDuchess`, `ChefTower` and `Cannoneer` become `PrincessTower`. `ChefTowerKing` is **not** renamed: the constant `TOWER_TROOP_KINGS` exists, but the function does not use it. It reaches the model under its own, untrained, embedding. That affects the 7 Chef decks. Passed as-is, per the policy.
- **Abilities:** the author's code keeps an ability button only for a deck with exactly one hero or champion. Its button is `own.abilities[0]`, and buttons 1–2 never trained. Pool decks with two or more ability cards never press one. The adapter maps the button to the crforge champion slot of that card, and the press must also be open in crforge's mask.

## 3. What the adapter feeds, and why

The author's converter from crforge to its format is not published. Its inputs were therefore matched to training where the checkpoint fixes them. Input columns that were always zero in training keep their (decayed) initial weights, absmax 0.014 against 0.1–9 for used columns (`spatial.entity.0`, `spatial.fuse.0`, `timing.network.0`):

- **Entities.** Characters and towers that are alive, with: type (through `trained_form`), x, y, owner, hp (None where crforge hides it), max_hp and level. `annotate_entities` fills kind and flying.
  - Shield, radius, deploy, stun, knockback and the status bits are left None. They never trained, which matches `field_dropout.unit_extras_keep: 0.0`.
  - **No effects and no projectiles** (`effects_keep: 0.0`). Their 6 columns and both presence flags never trained.
  - Enemy units underground show as unnamed rows (`<unknown>`), as crforge's screen rule shows them.
- **History.** `deployment_context`, status `recorded_prefix`, watermark 100 ms before the decision (`history_lag_ms`).
  - Own plays enter at the tick they were given, once the engine accepts them (`last_refusal` 0).
  - Enemy plays enter once crforge's screen shows the card, back-dated to the give tick (run − 20 ticks), with their point once shown.
  - Enemy champion abilities are read from the champion row's `ability_ticks`.
  - The author's v2 encoder always reduces history to the own-only view. The weights confirm it: those evidence columns are constant.
- **Arena evidence:** `estimated`, confidence 0, age `min(150, t)` ms (`arena_lag_ms`). The training rows never had `observed` and never had a nonzero confidence.
- **Own state:** through `fill_battle`'s live-caller overrides, the HUD a player sees.
  - **Hand and Next:** crforge's hand. A card whose play is still waiting (crforge keeps it in its slot for 20 ticks) has left the hand on the player's screen, so its place is taken by the queue's next card, marked not legal. The tracker the author built does the same at the play.
  - **Elixir:** crforge's elixir less `elixir_reserved` (the cost of waiting plays). Fractional, as the training tracker's was. crforge starts at 6.0, as does the tracker.
  - **Legal:** whether crforge's mask opens the card's slot.
  - Evolution counts, ability state, the clock and the opponent's elixir interval come from the author's own trackers over the public history.
- **Hand: known from tick 0, unlike training.** In training the hand was sometimes unknown: the hand cost-known columns trained, not constant. The author's tracker can only name the hand after four distinct own plays. The live overrides show it from the first tick, as the author's live harness did.
- **Legality grid** (`positions`): for each card in the hand, the landing tiles of crforge's mask rule 2 for its slot, in the model frame. The network reads it only to mask the gate. The decoder also masks cards and tiles with it.
- **Decoding:** the author's own order (`spatial_outcome_policy.choose`): sample the gate, then a legal hand card, then a legal tile. Temperature 1, the checkpoint's `action_temperature`, using the seat's own numpy generator. The model is not called when nothing is legal, since the gate could then only wait.
- **Command delay:** crforge's 20 ticks. The history and hand treat a play as made at the touch (as replays and the live HUD record it), not at its run.

## 4. Orientation (settled on human replays)

**Test.** Buttercup scored the human's actual card and tile at every human play in 20 IL_Replay battles (1,275 plays, crforge 16.635.8 rows), under each of the four frames. The adapter's full pipeline ran for each frame, including history and memory. Output: `out/orient_20.json`.

| Frame (model from seat) | log p(card) | log p(tile), legal | log p(tile), unmasked | placement mass on own half |
|---|---|---|---|---|
| **flip_y** (rows flipped) | **−0.855** | **−2.815** | −2.828 | **98.4%** |
| rot180 (rows flipped, x mirrored) | −0.853 | −2.820 | −2.833 | 98.4% |
| seat (as crforge) | −1.072 | −9.683 | −12.366 | 10.7% |
| mirror_x | −1.077 | −9.744 | −12.423 | 10.7% |

- **y: certain.** The model's own back line is y → 1, so crforge rows map as `row_model = 31 − row`. This agrees with the author's "enemy troop at y ≥ 0.45" pressure rule.
- **x: not identifiable, and not needed.**
  - flip_y against rot180, paired per play: +0.005 ± 0.013 nats (t = 0.39). flip_y is better in 10 of 20 battles.
  - The checkpoint trained with `field_dropout.mirror: 0.5`, so the model is mirror-invariant by construction.
  - The adapter uses **flip_y**: model x = seat x / 18000, model y = 1 − seat y / 32000.

## 5. Decision interval

**What the author's files say.** The checkpoint metadata has `shard_options.wait_stride_ms: 500` and `gate_window_ms: 500`. The gate was trained on snapshots 500 ms apart:

- wait samples every 500 ms, half of them kept (`wait_keep: 0.5`);
- play samples at the play;
- a ±50 ms wait guard around each play.

That is a cadence of **10 ticks**. Nothing in the code states a decision rate; this is the only cadence in the published files.

**Human reference.** IL_Replay games converted to crforge rows, 400 battles (800 seats), all-p1-standard, battles 100–499 in name order, `out/human_rates.json`.

| Measure | Mean | Median | p10–p90 |
|---|---|---|---|
| Plays per minute | 8.48 | 8.06 | 5.9–12.0 |
| Elixir leaked per minute | 1.66 | 0.83 | 0.14–3.46 |

"Leaked" is the elixir regenerated while at 10, counted every 5 ticks. The adapter keeps the same estimator for its own games.

The gate on human rows (5-tick spacing) gives mean p(play) 0.17 at the human's plays and 0.054 at waits.

**Sweep.** The same 5 matchups for every interval (seeds and decks drawn from the pool by usage weights, `--seed 20261205`). Each matchup is played twice with seats swapped, so 10 games per cell. Lily IL plays at its own 5-tick rate.

| Interval | vs scripted W-L (crowns for–against) | vs Lily IL W-L (crowns) | Plays/min (scr / Lily) | Leak/min (scr / Lily) | p(play) per call |
|---|---|---|---|---|---|
| 5 (250 ms) | 9-1 (1.9–0.5) | 2-8 (0.9–2.1) | 9.13 / 9.41 | 0.04 / 0.17 | 0.045 |
| **10 (500 ms)** | 9-1 (1.8–0.6) | 6-4 (1.7–1.7) | 8.25 / 8.50 | 1.05 / 0.67 | 0.076 |
| 15 (750 ms) | 6-4 (1.8–1.4) | 0-10 (0.5–2.0) | 6.87 / 7.26 | 3.14 / 4.41 | 0.096 |
| 20 (1 s) | 7-3 (1.3–1.2) | 1-9 (0.5–2.3) | 7.18 / 5.98 | 4.95 / 6.96 | 0.12 |
| Human (IL_Replay) | | | 8.48 (median 8.06, p10–p90 5.9–12.0) | 1.66 (median 0.83, 0.14–3.46) | |

There were no draws.

Two follow-ups compared 5 and 10:

- **A second Lily set** with 5 new matchups (`--seed 20261206`, 10 games each):
  - interval 5: 3-7, crowns 0.9–0.9, 8.71 plays/min, leak 0.41;
  - interval 10: 1-9, crowns 0.4–1.3, 7.87 plays/min, leak 1.66.

  Pooled over 20 games: **interval 5 5-15, interval 10 7-13.**
- **Head-to-head,** interval 10 against interval 5, 5 matchups with seats swapped (`out/h2h_i10_vs_i5.jsonl`): interval 10 went 4-6, crowns 1.2–1.6.

**Recommendation.** **10 ticks (500 ms)**, but the games do not single it out; the evidence for it is outside the win counts.

- **15 and 20 are clearly wrong.** They leak 2–4× the human rate, play below the human median, and went 1-19 against Lily.
- **5 against 10 is not settled by results.**
  - Pooled against Lily, 7-13 and 5-15; the head-to-head was 4-6. Every one of these is within noise at this size.
  - A few dozen more games would not settle it either. The difference, if any, is small.
- **Why 10 anyway:**
  - It is the only cadence in the author's files (`wait_stride_ms` and `gate_window_ms` 500). The gate's p(play) was calibrated on 500 ms snapshots.
  - At 5 ticks the gate gets twice the calls it was trained for. It then leaks almost nothing (0.04–0.4/min against a human median of 0.83), which humans never do, though plays/min stays human-like.
  - At 10 ticks both plays/min and leak sit closest to the human medians.
- **Ask the author** for the live harness's rate (§8). If it is not 500 ms, that rate should replace this choice.

## 6. CPU time per decision

**Setup.** Measured on a workstation (i7-1165G7, 4 cores / 8 threads), with no other Python running, though desktop work was ongoing.

- Interval 5, the most calls per game, against crforge-scripted: 1 matchup with seats swapped, 2 games.
- The process (bot and crforge's JVM child) was pinned to 1 or 2 physical cores, with torch threads to match.
- The 250 ms deadline was enforced (`--deadline`).
- Results in `out/timing_{1,2}core.jsonl`.

| Cores / torch threads | Model calls | Model forward + decode, ms: mean / p50 / p95 / max | Runner decision latency, ms: mean / p95 / max | Over 250 ms |
|---|---|---|---|---|
| 1 / 1 | 1,271 | 26 / 24–25 / 40–44 / 198 | 21–25 / 38–43 / 198 | **0** |
| 2 / 2 | 1,271 | 21–27 / 17–22 / 36–50 / 453 | 18–25 / 35–50 / 453 | **3** (2 and 1 in the two games) |

Ranges give the two games.

- **Typical cost.** One forward of the 32.6 M-parameter network costs about 25 ms on one core. p95 is under 50 ms, 5× inside the limit.
- **Two cores help little.** The median drops about 20%; the network is small enough that thread overhead eats most of the gain.
- **The over-limit decisions were single spikes** (386 and 453 ms) amid a 35–50 ms p95. They came on the 2-core run, which shares core 0 with the desktop, so they look like OS scheduling stalls on a busy PC rather than model cost.
- **Neither game's result or play counts changed.** Both runs went 2-0 with the same plays/min.
- **Earlier sweeps,** unpinned with two games in parallel and the deadline not enforced: model mean 17–30 ms, p95 40–55 ms, a single maximum of 214 ms.
- **Ladder hardware.** The rating machine should still be checked: 1 core, 1 thread is the safe setting. At interval 10 there are half as many calls.

## 7. Spec §8.4 checks

| Check | Result |
|---|---|
| 1. Field parity on recorded states | **Not possible.** The author's crforge → Buttercup converter is unpublished, so there is no home-pipeline input to compare with. The proxies are §4 (human-replay likelihood per frame) and §3 (inputs matched to the columns the weights show were used). |
| 2. Action round trip | Pure: all 576 tiles, model → seat → history point → model tile, exact in every frame (`out/roundtrip_pure.json`). Live, 4 games: 95 of 95 plays open in the mask, accepted, and carrying the intended tile centre within 1 game unit. The 1-unit offsets (41 of 95) are crforge's own seat-0 rounding, not the adapter's. Half a tile is allowed (`out/audit.json`). |
| 3. Seat symmetry | **Pass,** 6 games (`out/symmetry.json`). Both seats had the same deck; seat 1 copied seat 0's plays (same card, same own-frame tile), and the canonical model inputs were compared each decision. Hand fields were skipped when the two deals differed; shared-card legality rows, elixir and clock were always compared. 5 of 6 games were identical at every compared decision (59, 17, 17, 5 and 13 decisions). In the sixth (seed 9304), 17 of 127 compared decisions were identical. The divergence starts at tick 225, from crforge's 1-unit seat-0 rounding of a play point (the same offset as in check 2), and later differs only in unit positions downstream of it. The adapter introduced no asymmetry of its own. |
| 4. Hidden-information audit | crforge's seat view already leaves out every hidden field of spec §4.3. So the audit checks the read set instead. Each decision, a twin adapter got the same view with every header field and entity column the adapter does not read replaced by random values. That includes `enemy_elixir`, the enemy evolution counts, crowns, tower rows, refill timer, pending rows, targets, buffs, timers and aims. Over 4 games, 2,913 decisions and 1,872 model calls: model input bit-identical every time, actions identical (`out/audit.json`). |
| 5. Determinism | The same 2 games run twice through the runner: identical actions and state hashes (`out/determinism_*.jsonl`). |
| 6. Conformance | No errors, faults or illegal actions in any game here. In the runner: 116 games (100 sweep and follow-up, 10 head-to-head, 2 smoke, 4 determinism) plus the 4 timing games in §6. Outside it: 4 audit games and 6 symmetry games. Buttercup made 0 illegal actions and 0 bot errors, and no game had a fault. With the deadline enforced (§6 only), 3 decisions in the 2-core run were late. |

## 7b. Strength audit (6 Dec 2026)

Buttercup rated low on the board: generalist 750; specialist main deck 904; Hog 2.6 454. The author reports 11k trophies, but that was with a search, Hog and Goblin Barrel reflexes and tower-finisher rules, none of which is published.

**Fidelity.** On human replays the card log-likelihood (−0.855) is at the author's validation level. The frame is settled (§4), and the read set and actions pass (§7). Replays of 12 Hog 2.6 games show sensible placements: Hog Rider at the bridge in 40 of 54 plays, and Fireball in front of the enemy towers. No translation fault was found.

**Ablation.** Main deck (pool 115) against Lily Baseline, 30 matchups (60 games) per variant, identical seeds and opponent decks, deadline enforced, no late decisions:

| Variant | W-L | Crowns for–against |
|---|---|---|
| As published (alias on, temperature-1 sampling) | 21-39 | 0.83–1.35 |
| BarbLog alias off | 30-30 | 0.90–0.95 |
| Argmax card and tile (gate sampled) | 38-22 | 1.33–0.73 |

**Decision (6 Dec 2026):** rate it the creator's way, as published, with the alias and sampling. Improving it is up to the author.

The greedy setting stays a test option (`decoding="greedy"`); the board uses the default.

## 8. What blocks rating, and what to ask the author

Nothing blocks rating the bare model. Before it is listed:

- **Credit:** "Buttercup by B)" must be shown on its board page (licence).
- **Ask the author:**
  1. **BarbLog → Log alias.** The checkpoint has a trained `card:BarbLog`, and the alias makes it predict human Barbarian Barrel play clearly worse (§2). 68 pool decks are affected. Is the alias for an older model?
  2. **Decision cadence.** Confirm 500 ms (the shard `wait_stride_ms`, `gate_window_ms`), or give the live harness's rate.
  3. **Training inputs.** Did training rows use the HUD overrides (hand known from the start) or the tracker (hand unknown until four distinct plays)? What were the arena evidence values (age, confidence)? The weights show confidence was always 0 and `observed` never occurred.
  4. **`ChefTowerKing`** is not renamed to `KingTower` by `annotate_entities`, although `TOWER_TROOP_KINGS` says it should be. It has an untrained embedding (7 Chef decks).
  5. **Engine version:** game data 16.635.3 (Evo Giant disabled there), against our 16.635.8.
- **Known limits (passed through, not patched):**
  - no wrapper rules;
  - no ability in decks with two or more ability cards;
  - tower troops seen as Princess towers;
  - MinionGiant seen as BabyDragon;
  - the untrained-in-training cases above.
