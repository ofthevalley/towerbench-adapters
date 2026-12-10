# Light Probe Graveyard specialist (7 Dec 2026)

Source: [github.com/axiomgitt/Light-Probe-Clash-Royale](https://github.com/axiomgitt/Light-Probe-Clash-Royale) @ `217237d6` (MIT), weights from HF
`axiomgitt/clash-royale-graveyard-ai`. The deck is the one the author sent: pool deck 11
(Evo Furnace, Evo Knight, Ice Wizard hero, Barbarian Barrel, Goblin Hut, Graveyard, Poison, Skeletons; `deck11.json`).

The runtime is `../firstlight/fl_lightprobe/` (Everlight's adapter, unchanged, with the Light Probe weights).

On the board since 9 Dec 2026: `decoding="sample"` (the checkpoint's own PPO temperatures), entry
`spec-lightprobe-v7-sample`, placed from zero; the earlier argmax entry `spec-lightprobe-v7` is no longer rated.

## Files

| Path | What |
|---|---|
| `keys_v7.json`, `keys_v3.json` | catalog row keys of the two checkpoints, dumped with the author's own runtime (strict load passed) |
| `deck11.json` | the specialist deck |
| `smoke_light.py` | smoke run through `fl_everlight` (model path and pin patched, delay policy `earliest`) |

Not included: the checkpoints (`v7_upd_300.pt` sha256 `8c1da4ec…`, training_stage `v4-ppo-royalesim-v52`, update 300, the author's default; `v3_upd_300.pt` sha256 `67ed18a6…`, `v4-ppo-crforge`) and their 16.635 remaps (`light_v7_16635.pt` sha256 `ed921228…`, `light_v3_16635.pt` `e664135d…`). Put the remapped file at `lightprobe/light_v7_16635.pt` or set `LP_MODEL`.

## Findings

- V4 model, tensorizer, decoder, components and policy session are byte-identical to FirstLight_CR `yes-delay` (Everlight's branch).
- Both checkpoints are fine-tunes of Everlight (`v15-general-il100-kl5e-2-v80.pt`): median cosine to Everlight 0.9995 (v7) and 1.0 (v3) over 163 shared tensors.
- The checkpoints record no deck. `focus_decks_20.json` in the author's repo is upstream FirstLight's file, unchanged.
- Their catalogs: 457 archetypes, 27 abilities. Remap with `../firstlight/tools/migrate_everlight.py` (keys from the author's checkout, migrate with the Everlight bundle): 477 tensors copied; ability and effect catalogs already equal Everlight's; new rows: mech_source 1, control_path 8 (zero); dropped: 4 area archetypes (BalloonHeroBombExplosion, ChampionGuardCleave, GiantEvoRageBase, Zap_EV1_SpawnAOE_medium; none in deck 11) and 2 conditions.
- `extra` has no `delay_policy`; the Everlight loader would fall back to SAMPLE. Use `earliest`, as Everlight does.
- No search: one LSTM forward per 5-tick decision.

## Smoke (one CPU thread, deck 11 mirror vs ScriptedBot, seed 7, both seats)

| Model | Wins | Crowns | Plays/game | Abilities | Errors / illegal | ms per decision |
|---|---|---|---|---|---|---|
| Light v7 | 2/2 | 1–0, 1–0 | 23, 21 | 0 | 0 / 0 | 310, 284 |
| Everlight | 2/2 | 1–0, 1–0 | 27, 27 | 0 | 0 / 0 | 292, 291 |
