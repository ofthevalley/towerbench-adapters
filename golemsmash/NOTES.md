# GolemSmash

Upstream: [huggingface.co/willyy5/GolemSmash](https://huggingface.co/willyy5/GolemSmash) @ `f1fc2be` (MIT). Files: `bot.py` (sha256 `f7c27e4a…`), `model.onnx` (sha256 `8553771c…`, as the README lists).

No adapter is needed: the author's `bot.py` is a TowerBench bot (`towerbench.bots.Bot`) trained on crforge 16.635.8. Put the downloaded folder on `sys.path` and use it as published.

Roster entries (both named "GolemSmash"):

```json
{"id": "golemsmash", "factory": "bot:make", "max_batch": 1,
 "args": {"model_path": ".../model.onnx", "sha256": "8553771c…", "device": "cpu", "intra_threads": 1}}
```

- generalist: plays any pool deck;
- specialist (`spec-golemsmash`): the same entry with its own deck `golem-golemsmash` (Evo Elite Barbarians, Evo Zap, Hero Mini P.E.K.K.A, Bomber, Fireball, Golem, Night Witch, Phoenix; Tower Princess), in the eval repository's `pool/specialist_decks.json`.

ONNX inputs: observations `[B, 7024]` int32 and masks `[B, 2307]`; outputs `first_logp`, `tile_logp`, `value`. Sampling temperature 0.25 with the seat's generator. About 15 ms per decision on one CPU core.
