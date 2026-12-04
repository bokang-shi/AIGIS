# Named configurations

Canonical preset JSON files live in `src/aigis/configs/` so installed wheels contain the same settings as the source checkout:

- `aigis_default.json`
- `maccs_anchor.json`
- `moltar_pred_2025.json`

Use `aigis configurations` to inspect them. Pass a JSON file path or a `ChemicalConfig` instance to use explicitly changed supported fields. k is the reference-ligand budget; the prediction API/CLI's `top_k`/`--top-k` is the separate final protein budget K. Only named presets carry the frozen numerical-equivalence validation; configurability does not imply new settings have been optimized or validated.
