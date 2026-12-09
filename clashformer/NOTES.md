# ClashFormer v4

Upstream: [huggingface.co/azygod/clashformer-v2](https://huggingface.co/azygod/clashformer-v2) @ `13c7b62` (Apache-2.0). Files used: `crforge_v4_bot.py`, `v4_policy_best.pt` (sha256 `15100570…`), `v4_gate_best.pt` (sha256 `7722450f…`). They are not included here: download them into one folder and put it on `sys.path`.

The bot is crforge-native, so the adapter is only `clashformer_tb.py`: it adds TowerBench's `Bot` base class to the author's `ClashFormerV4Bot` (the runner asks every bot for `game_stats`). The author's code and settings are unchanged (argmax card and tile, play gate 0.45, min play gap 6 ticks, first decision tick 40, leak guard 100 ticks).

Roster entry:

```json
{"id": "clashformer-v4", "factory": "clashformer_tb:make",
 "args": {"checkpoint": ".../v4_policy_best.pt", "gate_checkpoint": ".../v4_gate_best.pt", "device": "cpu"},
 "vocabulary": "17.456.261209"}
```

## Data version (found 9 Dec 2026)

The model was trained on crforge main with game data **17.456.261209**. crforge numbers cards and entities by sorting the row names of one data version's tables, and the numbering changes between versions: from 16.635.8 (TowerBench's battles) to 17.456.261209, 119 of the deck pool's 120 cards change id. The author's bot passes the raw ids, so in 16.635.8 battles it reads the wrong cards in hand and the wrong units on the field. It still plays legal moves (legality comes from the mask).

Same 24 plain-deck games against crforge's ScriptedBot (same seeds and decks, seats swapped):

| Ids | Score | Crowns |
|---|---|---|
| as published (16.635.8 numbering) | 6/24 (25%) | 12–31 |
| translated by name to 17.456.261209 | 22/24 (92%) | 44–10 |
| author's report | 37/40 (92.5%) | |

TowerBench's runner does the translation for any bot whose roster entry names a `vocabulary` (eval repository, `towerbench/vocab.py`). Only the numbering changes; the card stats are 16.635.8's for every bot.
