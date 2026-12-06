# cr-rl-public PPO 724M (Graveyard) on crforge

Adapter for Superbaaaaber/cr-rl-public `ppo_step724051358.pt`, roster id `spec-crrl-graveyard`. Policy: the adapter only translates. Real crforge state goes through the author's own feature code; unknown stays unknown or zero; no added logic, lookahead or forced plays.

## Files

- `crrl_crforge.py`: table install, checkpoint loading, `SeatAdapter` (crforge seat view to the author's obs dict, model step, action decode).
- `crrl_bot.py`: `CrRl(PerSeatBot)` TowerBench bot; `make(**kw)`.
- `run_games.py`: smoke/trial runner on top of the unmodified towerbench runner (spec deck appended as an extra pool id).
- `spec_deck.json`, `ADAPTER.toml`.
- `tests/checks.py`: action round trip; input-scramble audit (`make_audit`).
- `tools/`: `inspect_ckpt.py`, `dump_meta.py`, `debug_one.py`, `human_replays.py`, `summarize.py`.
- `upstream/` (git-ignored): repo clone at commit `1e48faccf10f1465d4a88dd018959aafec7eeb0a`; weights not included.
- `out/`: results (`human_10.json` itself is not included; summary in `human_10_summary.json`).

## 1. Load safety

- File 141,636,354 bytes, sha256 `eb93bd3b44cefc18a059682aff80e82b435087bab05e46120e83e60eed90fef5`, release weights-2026-10-31.
- pickletools: 4 GLOBAL ops only (`collections.OrderedDict`, `torch.FloatStorage`, `torch.LongStorage`, `torch._utils._rebuild_tensor_v2`), 571 REDUCE, no STACK_GLOBAL/BUILD/INST/OBJ.
- Loaded with `torch.load(weights_only=True)` (the author's `Policy` uses `weights_only=False`; we do not). sha256 checked at every load.
- Payload: `model` (285 tensors, 35,386,365 parameters), `cfg`, `step` 724051358, `kind` 'ppo'.
- Upstream code was reviewed before running; it only ran on the evaluation cluster.

## 2. Vocabulary and card coverage

- Author unit vocab 562: all in crforge's 1466 except `IceWizardHeroCold` and `Valkyrie_MiniTornado_EV1_BUFF` (never seen as entities in our runs; would map to UNK).
- Author card vocab 145: all in crforge.
- The author's game tables (unpublished csv_logic and private crx catalog) are filled from crforge 16.635.8 tables with the same column rules (Base inheritance), into `cr_ai.env.tables` caches.
- Hero Tombstone's ability unit is `TombstoneHero_Monster_Passive` (a troop with an ability), so its ability option exists, consistent with the author's units() rule.

## 3. What the adapter feeds, and why

Everything goes through the author's code: rasterize, entities, entity_status, features (scalars, hand/deck features, hand_ext, ability_ext, form_charge, status, cell_xy), OpponentTracker, CollectorWatch, masks.

- Units: crforge entity rows to the author's UNIT_DTYPE in world coordinates. cls from crforge kind plus the spell/effect sets. Radius and air from the tables. Velocity = (dx, dy)/5 per tick.
- Hidden health bars: hp = max_hp (`hp_from_max`; the client shows no bar when undamaged). Trails (max_hp −1): hp and maxhp 0.
- Unknown rows: UNK.
- Own champion ability ready when crforge ability_state is READY (2) or NOT_ENOUGH_ELIXIR (9).
- Enemy plays: OpponentTracker fed from crforge's enemy play log (card, form, tick) once the card is shown. Enemy abilities from ability_ticks. Collector ages counted from first sight. King fired from KingProjectile.
- Pending own plays from pending rows and ability_command_ticks.
- Card mask: crforge slot open, and not Mirror (the author's rule). Tile mask: crforge mask rule 2. The author's own tile mask is computed only to record disagreement.
- Unknown stays unknown: enemy ability readiness 0; enemy units waiting to deploy are not shown; tunnels UNK until visible.

## 4. Orientation (human replays)

Proxy for field parity, since the author's engine is private: likelihood of human actions in 10 battles from the sub-standard dataset (600 plays), with the adapter fed each recorded seat view. Two frames compared: "world" (battle coordinates rebuilt, then the author's view rule: player 1 flips y) and "seat" (crforge seat frame fed as is).

| | world | seat |
|---|---|---|
| mean logp card | −1.032 | −1.045 |
| mean logp tile (crforge legal) | −4.266 | −4.255 |
| mean logp tile (unmasked) | −6.294 | −6.283 |
| troop tile logp | −4.260 | −4.262 |
| own-half mass on troop plays | 0.616 | 0.615 |
| p(no-op) at human plays / at waits | 0.567 / 0.881 | 0.566 / 0.870 |

- Paired world − seat: tile −0.011 ± 0.026, card +0.013 ± 0.007 (n = 600). No measurable difference, as expected: the two frames differ only by a left-right mirror for seat 0, and the game is nearly mirror-symmetric.
- World kept: it is the author's own rule.
- Author tile mask vs crforge legal tiles agree on 94.3% of cells; 42 of 600 human tiles fall outside the author's mask.
- For scale, a uniform tile over ~500 legal cells is about −6.2; the model gives −4.3.
- 27 plays had their slot closed in the crforge mask at the replay tick (skipped). 0 errors.

## 5. Decision interval

- One model step every 5 ticks (0.25 s), the author's `frame_skip`, LSTM state carried through the game.
- Training used deploy_delay 20 ticks and min_deploy_tick 90; crforge's own deploy delay is the same ~20 ticks and plays open at tick 90 in both. No extra rules added.
- Training latency d_act 0, d_obs 0: no artificial delay added.
- Decoding as the author's eval (`arena.Policy(stateful=True, temperature=1.0)` → `InferEngine._sample`): card head (policy_logits with the no-op bias) sampled at T=1, then the placement head on the sampled card sampled at T=1 over crforge-legal tiles. Inverse CDF with the seat's numpy generator (same distribution as Gumbel-max). fp16 autocast on GPU, fp32 on CPU.

## 6. Time per decision (the evaluation cluster)

Deadline 250 ms enforced. Model forward + decode, ms:

| Setup | Games | mean | p95 (median game / worst) | max | over 250 ms |
|---|---|---|---|---|---|
| 1 pinned core + V100, vs scripted | 20 | 9.57 | 10.98 / 22.59 | 139.87 | 0 |
| 1 pinned core + V100, vs Lily IL | 20 | 10.13 | 10.6 / 18.86 | 38.58 | 0 |
| 1 core CPU only, vs scripted | 8 | 30.22 | 40.5 / 54.9 | 111.45 | 0 |
| 1 core CPU only, vs Lily IL | 6 | 30.06 | 32.8 / 50.1 | 114.15 | 0 |

CPU on one core is safe (p95 well under 250 ms). Roster cost 6.0 is a placeholder in line with other ~30 ms bots.

## 7. Spec §8.4 checks

| Check | Result |
|---|---|
| pickletools + weights_only load | clean (see §1) |
| Field fidelity | not possible (private engine); human-replay proxy in §4 |
| Input audit (unread header/entity fields scrambled in a twin adapter) | 1370 calls, 0 input diffs, 0 action diffs |
| Action round trip (all view cells to crforge tile and back) | 1152 cells, 0 mismatches |
| Determinism (same seed, CPU) | identical actions and state hashes across two runs |
| Decision interval / delay as trained | 5 ticks; deploy delay and tick-90 opening match; no added delay |
| Smoke vs crforge-scripted (GPU) | 20-0, crowns 2.4 / 0, 0 illegal, 0 errors, 0 late, 7.43 plays/min, 37 abilities |
| Smoke vs crforge-scripted (CPU) | 8-0, 0 illegal, 0 errors, 0 late |
| Smoke vs lily-il-20261130 (GPU) | 20-0, crowns 1.25 / 0.05, 0 illegal, 0 errors, 0 late, 8.37 plays/min |
| Smoke vs lily-il-20261130 (CPU) | 6-0, 0 illegal, 0 errors, 0 late |

Smoke games: specialist on its own deck, opponent decks drawn from the pool (usage-weighted), both seats (each matchup played with seats swapped). Author tile-mask mass outside crforge-legal tiles averaged 5.1%.

## 8. Generalist trial

Pool decks for the model (it trained on random decks 70% of the time) vs lily-il-20261130, GPU: 8 games, 6-2, crowns 1.0 / 0.5, 0 illegal or errors, mean 10.45 ms, max 118 ms. Only 1 ability used. 567 unknown-unit rows (mostly trails).

## 9. Open questions and doubts

- **Card mask disagreement.** The author's card rule and crforge's differ on about 3–4% of decisions (372 in the replay set). Cause not pinned down (elixir floor or table differences). crforge's legality is used.
- **Level 11 vs 16.** The board is level 11; the model trained at 16. log1p(hp) features are absolute, so every unit looks weaker than in training. Board not changed, as instructed.
- **Tables.** crforge 16.635.8 vs the author's Oct 2026 base_1019; small balance differences possible.
- **Hidden-info choices:** hidden health bar read as undamaged; enemy ability readiness 0; enemy waiting deploys hidden; tunnels UNK until visible; velocity averaged over 5 ticks; collector age from first sight.
- **Deck slot 3 (evo + hero)** mapped to hero.
- **Mirror** never playable (the author's rule).
- **show_effects / obs_ext** were on for only the last ~40 M steps; ext weights are tiny (absmax 0.001–0.009), so those inputs barely matter.
- **Runner** has no fixed-deck support for specialist entries; `run_games.py` appends the spec deck as an extra pool id. The roster `deck` field is not read by the current runner.
- **Roster cost** 6.0 is a placeholder.
