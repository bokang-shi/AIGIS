# Expanded prediction and kinase assay selection

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

The optional RC6 model adds measurements from BindingDB patents through 2023 to ChEMBL 34. Use it for a second ranking of proteins with direct evidence. The default [integrated model](local-prediction.md) also transfers evidence to related proteins and covers the full 2,637-protein index. The models use different training exclusions, evidence and score scales. Compare their ranks and support for particular targets. An improvement in independent accuracy has yet to be established.

## Install and switch models

Use a new Python 3.11 environment and an authorised copy of the expanded archive. Run from the repository root. The public source contains no weights, assay data or kinase panel.

```bash
python -m pip install ".[gui,expanded]"
aigis expanded list
aigis expanded install expanded-cbp23-01.zip --model-dir ./models/rc6-expanded
aigis expanded verify --model-dir ./models/rc6-expanded
aigis-gui --expanded ./models/rc6-expanded --open-browser
```

The install command needs an unused destination. Keep each model version in its own folder. The loader checks six SHA-256 digests before use. You can set `AIGIS_EXPANDED_DIR` instead of supplying the directory on each call.

To compare the models in one session, reuse your existing compact and transfer directories read-only. If you already have an RC5 environment, leave it in place and run these commands in the RC6 environment.

```bash
python -m pip install ".[gui,compact,transfer,expanded]"
aigis-gui --compact ./models/general --transfer ./models/transfer --expanded ./models/rc6-expanded --open-browser
```

The first three tasks use the earlier models. Select a task labelled **expanded** for the new model. To run RC5 separately, stop the app with Ctrl+C, switch to your RC5 environment and launch `aigis-gui --compact ./models/general --transfer ./models/transfer --open-browser`. Source tags are `v0.4.0rc5` and `v0.4.0rc6`. Each requires its own matching software installation and authorised models.

## Rank proteins

Supply a SMILES string with one carbon-containing parent of 5 to 110 heavy atoms. The expanded model ignores separate inorganic fragments and rejects multiple organic fragments. In a batch CSV, use a `smiles` column and an optional `id` column. Use a new filename for each export.

```bash
aigis expanded predict --model-dir ./models/rc6-expanded --task general --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
aigis expanded predict --model-dir ./models/rc6-expanded --task inhibition --input molecules.csv --exclude PTGS2 --format csv --output ranked.csv
```

```python
from aigis.expanded import ExpandedPredictor

model = ExpandedPredictor("./models/rc6-expanded")
aspirin = "CC(=O)Oc1ccccc1C(=O)O"
hits = model.predict(aspirin, task="affinity", top_k=10)
batch = model.predict_many([aspirin, "CC(C)Cc1ccc(cc1)C(C)C(=O)O"],
                           task="general", exclude=["PTGS2"])
for target in hits["targets"]:
    print(target["rank"], target["symbol"], target["score"])
```

If you load all three directories through `aigis.predictor.TargetPredictor`, request `expanded`, `expanded-affinity` or `expanded-inhibition`. Check `predictor.tasks` for the installed choices. A standalone expanded model uses `general`, `affinity` and `inhibition`.

### How to read a list

| Task | Eligible human proteins | Evidence needed |
| --- | ---: | --- |
| General | 2,487 | A supported endpoint or a broader ChEMBL association |
| Affinity | 1,191 | An active Ki or Kd record |
| Inhibition | 1,740 | An active IC50 record |

Each training run used five molecular fingerprints and separate predictions for recorded activity, observation and response conditional on measurement. The predictor averages the outputs of three networks before normalisation. Each endpoint combines the recorded-activity signal (60%) with observation plus log conditional response (40%) on a log scale. General averages the two resulting target distributions and the broader ChEMBL distribution. Target counts describe training support by source and endpoint. The broad count is separate and can overlap with quantitative evidence.

Scores order targets for one molecule. They have no concentration units. The reported counts do not establish that an assay has been performed on the query. An absent record is unknown. Excluding known targets by unique symbol, UniProt accession or ChEMBL target ID filters the list before taking the requested number. It leaves scores unchanged and applies to every molecule in the batch. The model does not learn from exclusions.

## Choose two kinase assays

```bash
aigis expanded probes --model-dir ./models/rc6-expanded --pair EGFR ERBB2
```

```python
pair = model.probes("EGFR", "ERBB2")
for probe in pair["probes"]:
    print(probe["symbol"], probe["first_identity"], probe["second_identity"])
```

Use **Compare kinase pockets** in the app, `--panel` followed by symbols on the command line or `panel=[...]` in Python to restrict the available assays. The default panel contains 424 kinases. Choose two different candidates in one family. A third kinase must share at least 65 of 85 aligned pocket positions with each candidate. The tool selects the largest positive and negative differences in identity to the pair and declines if either direction is unavailable. Identity is the fraction of matching residues at shared positions.

The selector uses pocket similarity alone. It does not predict the assay outcome, update a molecular ranking or fit a dose-response model. Experimental feedback, quantitative potency correction and the research models trained with ExCAPE remain outside this release.
