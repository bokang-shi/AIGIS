# Fusion for human target prediction

> **Historical guide.** See [Architecture v1.0](architecture.md) for the current research framework or [earlier configurations and releases](legacy.md) for related instructions.

Fusion is the combined ranking in AIGIS 0.4.0rc7. It uses one authorised archive and runs locally on a CPU. It accepts a SMILES string and returns a ranked list of human proteins. Use this list to choose targets to investigate. A score describes a position in a shortlist and cannot tell you a concentration or the probability that a ligand will bind.

## Install once

Use 64-bit Python 3.11 in a fresh virtual environment. Follow the [environment setup](https://github.com/bokang-shi/AIGIS/blob/v0.4.0rc7/README.md#try-the-demonstration) and run these commands from the repository root.

```bash
python -m pip install ".[gui,fusion]"
aigis fusion list
aigis fusion install fusion-bg-01.zip --model-dir ./models/rc7
aigis fusion verify --model-dir ./models/rc7
aigis-gui --fusion ./models/rc7 --open-browser
```

The archive is distributed separately to authorised users. The public demonstration uses synthetic data. Keep the ZIP and allow about 3.8 GB more for the installed files. Installation checks each file against a SHA-256 digest recorded in the software. Choose an unused directory. If the model is already installed, use `verify` and skip `install`. The app checks the files at startup, so the first prediction can take longer.

Select **Fusion** and enter one organic molecule with 5 to 110 heavy atoms. An inorganic counterion can be present. When there is more than one carbon-containing fragment, supply the intended parent molecule. Check the returned parent SMILES.

## Make a prediction

```bash
aigis fusion predict --model-dir ./models/rc7 --smiles "CC(=O)Oc1ccccc1C(=O)O" --top-k 10
```

For several queries, put the structures in `queries.csv` with a header containing `id,smiles`. The ID is optional. Choose a new output filename.

```bash
aigis fusion predict --model-dir ./models/rc7 --input queries.csv --format csv --output predictions.csv
```

The equivalent Python call uses the same installed directory. Reuse the predictor for a batch.

```python
from aigis.fusion import FusionPredictor

model = FusionPredictor("./models/rc7")
result = model.predict("CC(=O)Oc1ccccc1C(=O)O", top_k=10)
for hit in result["targets"]:
    print(hit["rank"], hit["symbol"], hit["broad_rank"], hit["general_rank"])

batch = model.predict_many(["CC(=O)Oc1ccccc1C(=O)O", "Cn1c(=O)c2c(ncn2C)n(C)c1=O"])
```

For the shared interface, use `TargetPredictor(fusion_dir="./models/rc7")` from `aigis.predictor` and pass `task="fusion"` to `predict` or `predict_many`. Alternatively, set `AIGIS_FUSION_DIR` to the installed directory.

## Read a result

The index contains 2,637 human proteins. Of these, 2,530 have a positive annotation in at least one reference set. Another 15 have only weak assay records and 92 have no direct record. Being listed in the index does not establish that a protein can be predicted from its sequence alone.

- **Broad rank** uses molecular classifiers and nearby compounds in ChEMBL 34. The value is blank when the broad model has no direct support for the protein.
- **General rank** comes from the internal assay model. It combines affinity, inhibition and broader associations. It is a component of Fusion. The older standalone General task uses its own models and can give a different order.
- **Closest match** (the `closest_active` field) gives the highest mean Dice similarity to a retrieved ligand with a positive record for this protein. This can be a broad association even if both assay counts are zero. **Active / weak** counts assay records in the ChEMBL and BindingDB patent reference sets. Counts can include multiple endpoints for a ligand. A missing record gives no evidence for either outcome.
- **Broad weight** shows how much weight one part of the model gives to broad evidence relative to assay evidence. It changes with the query and protein. The final ranking also uses other terms, including estimated activity when measured and support for sparsely studied proteins.
- **Score** is a relative weight over the 64 reranked candidates. These weights sum to one across all 64, even when fewer targets are requested. Ranks 65 to 2,637 keep their initial proposal order and have blank scores. The requested length does not change the ordering.

Fusion first combines three lists from broad evidence, assay evidence and assay evidence supplemented by local neighbours. A protein can enter the shortlist through any of these routes. The ranker uses evidence for and against activity and relationships to other proteins to resolve differences among the candidates. A well-studied protein can rank highly in part because more assays have been reported for it. Check both counts and the closest ligand match.

## Compare or restore earlier versions

You can use the previous archives in the RC7 workbench without copying them. Install only the extras for the models you have and omit any unused directory arguments.

```bash
python -m pip install ".[gui,fusion,compact,transfer,expanded]"
aigis-gui --fusion ./models/rc7 --compact ./models/general --transfer ./models/transfer --expanded ./models/rc6-expanded --open-browser
```

Select the desired task in the app. Known-target exclusions and kinase assay selection belong to the [expanded models](expanded.md). Use the [earlier workflow](local-prediction.md) for the paired endpoints.

For the exact earlier software, use a separate checkout and environment for each tag. For example, run `git worktree add --detach ../AIGIS-rc6 v0.4.0rc6` in a Git clone, then follow that checkout’s README with its original model directories. Use `v0.4.0rc5` for RC5. No retraining or replacement of installed files is required.
